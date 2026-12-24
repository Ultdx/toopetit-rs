//! A body held still where it is (`PhysicsEngine::hold_still`), and let go.

use glam::{DQuat, DVec3};
use rapier3d::prelude::RigidBodyHandle;
use rustc_hash::FxHashSet;
use slotmap::SlotMap;
use tp_math::IVec3;
use tp_physics::{BodyKind, ObjectId, PhysicsEngine, StaticMatter};
use tp_voxel::{BrickKey, Palette, SparseVolume, chunk_shapes};

/// Held still, a body stays where it is to the bit whatever falls on it, which comes to rest there; let go, it leaves as fast as it was, what pushed it
/// meanwhile counted.
#[test]
fn a_body_held_still_bears_what_falls_on_it_and_goes_on_as_it_was() {
    let palette = Palette::new();
    let mut ids: SlotMap<ObjectId, ()> = SlotMap::with_key();
    let mass = |m: u8| palette.material(m).map_or(0.0, |mat| mat.density) * 1e-6;
    let mut engine = PhysicsEngine::new(DVec3::ZERO);
    let mut cube = |engine: &mut PhysicsEngine, y: f64, v: DVec3| {
        let mut vol = SparseVolume::new(IVec3::splat(32));
        (0..8).for_each(|k| vol.set_uniform(BrickKey::new(k & 1, k >> 1 & 1, k >> 2), 1));
        let shapes = chunk_shapes(&vol, IVec3::ZERO, IVec3::splat(32), 8, &mass, 1).shapes;
        let h = engine.insert_body(BodyKind::Dynamic, DVec3::new(0.0, y, 0.0), DQuat::IDENTITY, v, DVec3::ZERO, 0.0, 0.0);
        engine.attach_voxel_shapes(h, ids.insert(()), &shapes, DVec3::ZERO, DQuat::IDENTITY, false, true);
        h
    };
    let (low, high) = (cube(&mut engine, 1.0, DVec3::new(2.0, 0.0, 0.0)), cube(&mut engine, 1.6, DVec3::ZERO));
    let statics = StaticMatter::new(&palette);
    let live: FxHashSet<RigidBodyHandle> = [low, high].into_iter().collect();
    let none = FxHashSet::default();
    engine.hold_still(low);
    let at = *engine.bodies[low].position();
    for tick in 1..=240 {
        engine.step(1.0 / 60.0, tick, &statics, &palette, &[], &live, &none, &[]);
        assert_eq!(*engine.bodies[low].position(), at, "step {tick}");
    }
    let (p, _, v, _, _) = engine.body_pose(high).unwrap();
    assert!((p.y - 1.32).abs() < 0.01 && v.length() < 0.02, "what fell on it at {p:?}, {v:?}");
    let m = f64::from(engine.bodies[low].mass());
    engine.apply_impulse(low, DVec3::new(0.0, 0.0, 0.5 * m));
    let kept = engine.held_motion(low).unwrap().0;
    assert!(kept.distance(DVec3::new(2.0, 0.0, 0.5)) < 1e-5 && *engine.bodies[low].position() == at, "{kept:?}");
    engine.let_go(low);
    let (_, _, v, _, asleep) = engine.body_pose(low).unwrap();
    assert!(!asleep && v == kept && engine.held_motion(low).is_none(), "{v:?}");
    engine.step(1.0 / 60.0, 241, &statics, &palette, &[], &live, &none, &[]);
    assert!(engine.body_pose(low).unwrap().0.x > 0.02, "it goes on");
}
