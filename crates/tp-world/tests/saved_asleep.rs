//! What was saved asleep sleeps on in the world loaded, whatever it touches.

use glam::{DQuat, DVec3, IVec3};
use tp_physics::ObjectId;
use tp_voxel::{Palette, SparseVolume};
use tp_world::saved::ObjectSave;
use tp_world::{Command, FIXED_DT, Mode, VoxelWorld};

fn world() -> VoxelWorld {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    w.refresh_statics();
    w
}

fn steps(w: &mut VoxelWorld, n: usize) {
    for _ in 0..n {
        w.step(FIXED_DT);
    }
}

/// Where a body is, whether it sleeps.
fn pose(w: &VoxelWorld, id: ObjectId) -> (DVec3, bool) {
    let b = w.physics.body_pose(w.objects[id].body.expect("a body")).unwrap();
    (b.0, b.4)
}

/// A slab, a block on it and a block apart, saved once all of them sleep.
fn pile() -> [ObjectSave; 3] {
    let mut w = world();
    let ground = w.terrain.ground_height_m(0.0, 0.0);
    let stone = w.palette.material_index("stone").unwrap();
    let ids = [("slab", [60, 10, 60], [0.0, 0.0]), ("on it", [20, 20, 20], [0.2, 0.1]), ("apart", [20, 20, 20], [1.5, 0.0])].map(|(name, size, [x, y])| {
        let mut v = SparseVolume::new(IVec3::from_array(size));
        for k in 0..size.iter().product::<i32>() {
            v.set(k % size[0], k / size[0] % size[1], k / (size[0] * size[1]), stone);
        }
        w.add_object(name, Mode::Rigid, v, DVec3::new(x, ground + y + 0.01, 0.2 * f64::from(size[0] < 60)), DQuat::IDENTITY)
    });
    steps(&mut w, 400);
    ids.map(|id| {
        let s = w.save_object(id, true).unwrap();
        assert!(s.asleep, "{} sleeps", s.name);
        s
    })
}

fn load(saved: &[ObjectSave; 3]) -> (VoxelWorld, [ObjectId; 3]) {
    let mut w = world();
    let ids = [0, 1, 2].map(|k| w.load_object(&saved[k]).unwrap());
    (w, ids)
}

/// Rapier wakes two bodies when it first finds that they touch: a pile loaded was awake for a second or more, and read its ground meanwhile.
#[test]
fn a_pile_saved_asleep_sleeps_on() {
    let saved = pile();
    let (mut w, ids) = load(&saved);
    for step in 1..=60 {
        steps(&mut w, 1);
        for (id, s) in ids.iter().zip(&saved) {
            let (at, asleep) = pose(&w, *id);
            let moved = at.distance(DVec3::from_array(s.p));
            assert!(asleep && moved < 1e-5, "step {step}: {} asleep {asleep}, moved {moved:.6} m", s.name);
        }
    }
    // (and they are bodies as any: one pushed goes, and lies down again)
    let m = f64::from(w.physics.bodies[w.objects[ids[1]].body.unwrap()].mass());
    w.apply_command(Command::Push { object: ids[1], impulse: DVec3::Y * 2.0 * m, point: None });
    steps(&mut w, 10);
    assert!(pose(&w, ids[1]).0.y > saved[1].p[1] + 0.1, "thrown up");
    steps(&mut w, 400);
    assert!(pose(&w, ids[1]).1 && (pose(&w, ids[1]).0.y - saved[1].p[1]).abs() < 0.02, "{:?}", pose(&w, ids[1]));
}

/// One of them saved as it moved: what it touches is awake with it, held by its ground, and all lie down again.
#[test]
fn what_touches_one_that_moves_wakes_with_it() {
    let mut saved = pile();
    (saved[1].asleep, saved[1].v) = (false, [0.3, 0.0, 0.0]);
    let (mut w, ids) = load(&saved);
    steps(&mut w, 1);
    assert_eq!(ids.map(|id| pose(&w, id).1), [false, false, true]);
    steps(&mut w, 400);
    for (id, s) in ids.iter().zip(&saved) {
        let (at, asleep) = pose(&w, *id);
        assert!(asleep && (at.y - s.p[1]).abs() < 0.01, "{} asleep {asleep}, {:.3} m from the height it was at", s.name, at.y - s.p[1]);
    }
    assert!(pose(&w, ids[1]).0.x > saved[1].p[0] + 0.001, "it moved on");
}
