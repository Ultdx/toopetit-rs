//! A blast in a wall (`fractureBody`, `stepFractures`): read over the steps, written with its pieces in one; bodies, pieces that fly, lumps
//! and dust; every cell accounted for, everything at rest a while later.

use glam::{DQuat, DVec3, IVec3};
use tp_voxel::{BrickKey, Palette, SparseVolume};
use tp_world::{Command, CommandOutcome, FIXED_DT, Mode, VoxelWorld};

/// The cells of a matter in the world: its objects' and its columns'.
fn cells_of(w: &VoxelWorld, m: u8) -> u64 {
    let of = |v: &SparseVolume| -> u64 {
        let detailed: u64 = v.bricks.values().map(|b| b.cells.iter().filter(|&&c| c == m).count() as u64).sum();
        detailed + v.uniform.iter().filter(|e| *e.1 == m).map(|e| u64::from(v.brick_count_ref(*e.0))).sum::<u64>()
    };
    w.objects.values().map(|o| of(&o.volume)).sum::<u64>() + w.terrain.columns.values().map(|c| of(&c.volume)).sum::<u64>()
}

#[test]
fn a_blast_breaks_a_wall_over_the_steps_and_loses_nothing() {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 30;
    w.terrain.preload_around(DVec3::ZERO, 0, 4000);
    let concrete = w.palette.material_index("concrete").unwrap();
    let mut wall = SparseVolume::new(IVec3::new(320, 240, 32));
    for bz in 0..2u32 {
        for by in 0..15u32 {
            for bx in 0..20u32 {
                wall.set_uniform(BrickKey::new(bx, by, bz), concrete);
            }
        }
    }
    let ground = w.terrain.ground_height_m(0.0, 0.0);
    let id = w.add_object("wall", Mode::Static, wall, DVec3::new(-1.6, ground, -0.16), DQuat::IDENTITY);
    w.refresh_statics();
    w.step(FIXED_DT);
    let before = cells_of(&w, concrete);
    let CommandOutcome::Explode(r) =
        w.apply_command(Command::Explode { center: DVec3::new(0.0, ground + 1.2, 0.2), radius_m: 0.5, force: 800.0, ignite: false, seed: 5 })
    else {
        panic!("no report")
    };
    assert_eq!(r.fractured_objects, 1);
    assert_eq!(w.objects[id].volume.solid_count, before, "nothing leaves before its pieces do");
    let (mut read, mut longest) = (0, (0, 0.0f64));
    for i in 0..900 {
        w.step(FIXED_DT);
        read += usize::from(w.fractures.stats.done == 0);
        if w.stats.step_ms > longest.1 {
            longest = (i, w.stats.step_ms);
        }
    }
    let s = w.fractures.stats;
    eprintln!("read in {read} steps, longest {longest:?}, {s:?}, {} grains laid, {} lost", w.loose_laid, w.loose_lost);
    assert!(s.done == 1 && (1..=4).contains(&s.bodies) && s.chunks > 0, "{s:?}");
    assert!(!w.fractures.busy() && w.granular.grains.is_empty(), "still breaking");
    assert!(w.flying_chunks.is_empty(), "{} pieces still flying", w.flying_chunks.len());
    let mut fell = 0;
    for (_, o) in w.objects.iter().filter(|(_, o)| o.fragment) {
        let v = o.body.and_then(|h| w.physics.body_pose(h)).map_or(DVec3::ZERO, |p| p.2);
        assert!(v.length() < 0.5, "{} still moving at {:.2} m/s", o.name, v.length());
        fell += u64::from(o.world_aabb().1.y < ground - 0.5);
    }
    assert_eq!(fell, 0, "pieces under the ground");
    assert_eq!(cells_of(&w, concrete) + s.dust + w.loose_lost, before, "every cell of concrete somewhere");
}
