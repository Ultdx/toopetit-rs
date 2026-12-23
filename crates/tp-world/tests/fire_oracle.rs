//! The fire as the oracle's (`physics/fire.ts` over `VoxelWorld.fireWorld`), stepped alone in a small world: a wooden table, two
//! wooden crates side by side (the fire goes from one object to the next), a cloth block, a stone floor; a wind, and a second case with
//! rain. Golden: `tools/oracle/dump_fire.mjs` (`tests/data/fire/`): the ignite command's count, then every 20 steps the bricks on fire
//! in their order (object, key, lit, burnt), the stats and the steam left; at the end each object's bricks (FNV-1a 64 of their cells).

use std::path::Path;

use glam::DVec3;
use serde_json::Value;
use slotmap::Key;
use tp_scene::{FsAssetSource, load_scene};
use tp_world::VoxelWorld;

fn fnv(cells: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in cells {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}

fn run(case: &Value, dir: &Path) {
    let name = case["name"].as_str().unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&load_scene(&format!("fire-{name}"), &FsAssetSource::new(dir)).unwrap());
    let ids: Vec<_> = w.objects.keys().collect();
    let names: Vec<String> = w.objects.values().map(|o| o.name.clone()).collect();
    let index = |r: u64| ids.iter().position(|id| id.data().as_ffi() == r).map_or(-1, |i| i as i64);
    let p = &case["point"];
    let point = DVec3::new(p[0].as_f64().unwrap(), p[1].as_f64().unwrap(), p[2].as_f64().unwrap());
    let lit = w.ignite(point, case["radius"].as_f64().unwrap());
    assert_eq!(lit as u64, case["lit"].as_u64().unwrap(), "{name}: bricks lit by the command");
    let frames = case["frames"].as_array().unwrap();
    let mut f = 0;
    let last = frames.last().unwrap()["step"].as_u64().unwrap();
    for s in 1..=last {
        w.tick += 1;
        w.step_fire();
        if s % 20 != 0 {
            continue;
        }
        let g = &frames[f];
        f += 1;
        let burning: Vec<[i64; 4]> = w.fire.bricks().map(|b| [index(b.o), b.key.0 as i64, b.lit as i64, b.burnt as i64]).collect();
        let want: Vec<[i64; 4]> = g["burning"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| {
                let b = b.as_array().unwrap();
                [b[0].as_i64().unwrap(), b[1].as_i64().unwrap(), b[2].as_i64().unwrap(), b[3].as_i64().unwrap()]
            })
            .collect();
        let st = &g["stats"];
        let stats = [w.fire.stats.cells, w.fire.stats.lit, w.fire.stats.out, w.fire.stats.turns];
        let want_stats = [st["cells"].as_u64().unwrap(), st["lit"].as_u64().unwrap(), st["out"].as_u64().unwrap(), st["turns"].as_u64().unwrap()];
        if burning != want || stats != want_stats || w.fire.steam.len() as u64 / 3 != g["steam"].as_u64().unwrap() {
            let first = burning.iter().zip(&want).position(|(a, b)| a != b);
            panic!(
                "{name}: step {s}: {} bricks on fire against {}, stats {stats:?} against {want_stats:?}, steam {} against {}; first difference at {first:?}: {:?} against {:?}",
                burning.len(),
                want.len(),
                w.fire.steam.len() / 3,
                g["steam"],
                first.map(|i| burning[i]),
                first.map(|i| want[i]),
            );
        }
    }
    assert_eq!(f, frames.len());
    for (o, g) in case["objects"].as_array().unwrap().iter().enumerate() {
        assert_eq!(names[o], g["id"].as_str().unwrap(), "{name}: objects in the oracle's order");
        let v = &w.objects[ids[o]].volume;
        let mut keys: Vec<u32> = v.bricks.keys().chain(v.uniform.keys()).map(|k| k.0).collect();
        keys.sort_unstable();
        let got: Vec<(u32, String)> = keys.iter().map(|&k| (k, fnv(&v.brick_data(tp_voxel::BrickKey(k))[..]))).collect();
        let want: Vec<(u32, String)> = g["bricks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| (b[0].as_u64().unwrap() as u32, b[1].as_str().unwrap().to_string()))
            .collect();
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert!(got.len() == want.len() && differ == 0, "{name}: {}: {} bricks against {}, {differ} differ", names[o], got.len(), want.len());
    }
}

#[test]
fn the_fire_burns_as_in_the_oracle() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fire");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("fire.json")).unwrap()).unwrap();
    for case in golden["cases"].as_array().unwrap() {
        run(case, &dir);
    }
}

/// What the fire burns to air is an edit (the oracle's `writeBricks`): a stone cap on a cloth post, over a stone floor, comes off once
/// the post has burnt and falls to the floor; none of its stone lost, none left where the post stood.
#[test]
fn what_burns_away_drops_what_it_held() {
    use glam::{DQuat, IVec3};
    use tp_voxel::{BrickKey, Palette, SparseVolume};
    use tp_world::{Command, Mode};
    let palette = Palette::new();
    let (cloth, stone) = (palette.material_index("cloth").unwrap(), palette.material_index("stone").unwrap());
    let mut w = VoxelWorld::new_empty(palette);
    // (its objects alone: no flat ground of grass under them to burn)
    w.terrain.flat_ground = false;
    let mut floor = SparseVolume::new(IVec3::new(128, 16, 128));
    for x in 0..8 {
        for z in 0..8 {
            floor.set_uniform(BrickKey::new(x, 0, z), stone);
        }
    }
    w.add_object("floor", Mode::Static, floor, DVec3::new(-0.6, -0.16, -0.6), DQuat::IDENTITY);
    let mut post = SparseVolume::new(IVec3::new(16, 32, 16));
    post.set_uniform(BrickKey::new(0, 0, 0), cloth);
    post.set_uniform(BrickKey::new(0, 1, 0), stone);
    let id = w.add_object("post", Mode::Static, post, DVec3::ZERO, DQuat::IDENTITY);
    w.apply_command(Command::Ignite { center: DVec3::new(0.08, 0.08, 0.08), radius_m: 0.1 });
    assert_eq!(w.fire.len(), 1);
    let stone_in = |w: &VoxelWorld| {
        let mut n = 0u64;
        for o in w.objects.values() {
            o.volume.each(|_, _, _, m| n += (m == stone) as u64);
        }
        n
    };
    let before = stone_in(&w);
    for _ in 0..600 {
        w.step(tp_world::FIXED_DT);
    }
    assert!(w.fire.is_empty());
    let left = w.objects[id].volume.solid_count;
    assert_eq!(left, 0, "the post kept {left} cells: its cap stayed in the air");
    assert_eq!(stone_in(&w), before, "stone lost");
}

/// A crown burnt away leaves its scraps as rubble (the oracle's `RUBBLE_VOXELS`: a piece of 64 cells or fewer is a grain laid as
/// matter where it lands), never an object each: with them, a crown of 4 × 3 × 4 bricks left 7 076 objects.
#[test]
fn a_burnt_crown_leaves_rubble_not_objects() {
    use glam::{DQuat, IVec3};
    use tp_voxel::{BrickKey, Palette, SparseVolume};
    use tp_world::{Command, Mode};
    let palette = Palette::new();
    let (foliage, stone, wood) =
        (palette.material_index("foliage").unwrap(), palette.material_index("stone").unwrap(), palette.material_index("wood").unwrap());
    let mut w = VoxelWorld::new_empty(palette);
    // (its objects alone: no flat ground of grass under them to burn)
    w.terrain.flat_ground = false;
    let mut floor = SparseVolume::new(IVec3::new(256, 16, 256));
    for x in 0..16 {
        for z in 0..16 {
            floor.set_uniform(BrickKey::new(x, 0, z), stone);
        }
    }
    w.add_object("floor", Mode::Static, floor, DVec3::new(-1.28, -0.16, -1.28), DQuat::IDENTITY);
    let mut tree = SparseVolume::new(IVec3::new(64, 96, 64));
    for y in 0..3 {
        tree.set_uniform(BrickKey::new(1, y, 1), wood);
    }
    for x in 0..4 {
        for y in 3..6 {
            for z in 0..4 {
                tree.set_uniform(BrickKey::new(x, y, z), foliage);
            }
        }
    }
    w.add_object("tree", Mode::Static, tree, DVec3::new(-0.32, 0.0, -0.32), DQuat::IDENTITY);
    w.apply_command(Command::Ignite { center: DVec3::new(0.0, 0.7, 0.0), radius_m: 0.3 });
    for _ in 0..900 {
        w.step(tp_world::FIXED_DT);
    }
    assert!(w.fire.is_empty());
    // (its pieces over 64 cells: some fifty, all fallen; half of them hung over the others while a scrap a few cells under one held it)
    assert!(w.objects.len() < 80, "{} objects after the crown burnt", w.objects.len());
}

/// Rubble lands where an object holds it: a small stone cap (64 cells, a rubble grain) on a cloth post over a stone floor, no
/// terrain: once the post has burnt, its stone is laid on the floor, none lost, no grain left in flight.
#[test]
fn rubble_is_laid_on_the_object_under_it() {
    use glam::{DQuat, IVec3};
    use tp_voxel::{BrickKey, Palette, SparseVolume};
    use tp_world::{Command, Mode};
    let palette = Palette::new();
    let (cloth, stone) = (palette.material_index("cloth").unwrap(), palette.material_index("stone").unwrap());
    let mut w = VoxelWorld::new_empty(palette);
    w.terrain.flat_ground = false;
    let mut floor = SparseVolume::new(IVec3::new(128, 16, 128));
    for x in 0..8 {
        for z in 0..8 {
            floor.set_uniform(BrickKey::new(x, 0, z), stone);
        }
    }
    w.add_object("floor", Mode::Static, floor, DVec3::new(-0.6, -0.16, -0.6), DQuat::IDENTITY);
    let mut post = SparseVolume::new(IVec3::new(16, 20, 16));
    post.set_uniform(BrickKey::new(0, 0, 0), cloth);
    for x in 6..10 {
        for y in 16..20 {
            for z in 6..10 {
                post.set(x, y, z, stone);
            }
        }
    }
    let id = w.add_object("post", Mode::Static, post, DVec3::ZERO, DQuat::IDENTITY);
    let stone_in = |w: &VoxelWorld| {
        let mut n = 0u64;
        for o in w.objects.values() {
            o.volume.each(|_, _, _, m| n += (m == stone) as u64);
        }
        n
    };
    let before = stone_in(&w);
    w.apply_command(Command::Ignite { center: DVec3::new(0.08, 0.08, 0.08), radius_m: 0.1 });
    for _ in 0..600 {
        w.step(tp_world::FIXED_DT);
    }
    assert!(w.fire.is_empty());
    let mut left = 0u64;
    w.objects[id].volume.each(|_, _, _, m| left += (m == stone) as u64);
    let flying = w.granular.grains.iter().filter(|g| !g.resting).count();
    assert_eq!(flying, 0, "grains still in flight");
    assert_eq!(stone_in(&w), before, "stone lost (the cap's left on the post: {left})");
}
