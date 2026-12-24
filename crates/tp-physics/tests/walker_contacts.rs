//! A walking capsule meeting a body on a voxel floor.
use glam::{DQuat, DVec3};
use rapier3d::prelude::{ColliderBuilder, RigidBodyHandle, Vector};
use rustc_hash::FxHashSet;
use slotmap::SlotMap;
use std::sync::Arc;
use tp_math::IVec3;
use tp_physics::{
    BodyKind, Character, ContactBodyTask, ObjectId, PhysicsEngine, StaticMatter, StaticObjectEntry, WalkerImpact, WalkerQueries, WalkerResponse,
    WalkerState, walk_step,
};
use tp_voxel::{BrickKey, Palette, SparseVolume, chunk_shapes};

const DT: f64 = 1.0 / 60.0;

struct Floor<'a>(&'a PhysicsEngine);
impl WalkerQueries for Floor<'_> {
    fn displacement(&self, w: &WalkerState, axis: usize, d: f64) -> f64 {
        self.0.walker_displacement(w, axis, d)
    }
    fn area(&mut self, _: &WalkerState, _: f64) -> bool {
        true
    }
    fn sweep_clear(&mut self, _: &WalkerState, _: usize, _: f64) -> bool {
        true
    }
    fn ray(&mut self, o: DVec3, d: DVec3, length: f64, _: bool) -> Option<f64> {
        (d.y == -1.0 && o.y >= 0.0 && o.y <= length).then_some(o.y)
    }
}

fn character(p: &mut PhysicsEngine, feet: DVec3) -> Character {
    Character::spawn(&mut p.bodies, &mut p.colliders, &p.origin, feet, 0.22, 1.7, 0.35, 1.1, false)
}

fn step(p: &mut PhysicsEngine, tick: u64, statics: &StaticMatter, palette: &Palette, body: RigidBodyHandle, id: ObjectId) {
    let (pos, rot, lv, av, sleeping) = p.body_pose(body).unwrap();
    let rb = &p.bodies[body];
    let task = ContactBodyTask {
        body,
        primary_object: id,
        world_pos: pos,
        rotation: rot,
        world_com: p.origin.rapier_to_world(rb.center_of_mass()),
        linvel: lv,
        angvel: av,
        mass: rb.mass() as f64,
        over_missing: false,
        skip_terrain: false,
        first_placement: tick == 0,
        ignored: FxHashSet::default(),
        breaking_objects: FxHashSet::default(),
    };
    let mut live = FxHashSet::default();
    live.insert(body);
    p.step(DT, tick, statics, palette, if sleeping { &[] } else { std::slice::from_ref(&task) }, &live, &FxHashSet::default(), &[]);
}

#[test]
fn walker_meets_a_dynamic_body_on_a_voxel_floor() {
    let palette = Palette::new();
    let mut ids = SlotMap::<ObjectId, ()>::with_key();
    let mut floor = SparseVolume::new(IVec3::new(384, 16, 96));
    for bx in 0..24 {
        for bz in 0..6 {
            floor.set_uniform(BrickKey::new(bx, 0, bz), 1);
        }
    }
    let mut statics = StaticMatter::new(&palette);
    let lo = DVec3::new(-1.28, -0.16, -0.48);
    statics.set_objects(vec![StaticObjectEntry {
        id: ids.insert(()),
        position: lo,
        inv_rotation: DQuat::IDENTITY,
        lo,
        hi: DVec3::new(2.56, 0.0, 0.48),
        dims: [384, 16, 96],
        revision: 1,
        volume: Arc::new(floor),
    }]);
    let id = ids.insert(());
    let mut cube = SparseVolume::new(IVec3::splat(16));
    cube.set_uniform(BrickKey::new(0, 0, 0), 1);
    let shapes = chunk_shapes(&cube, IVec3::ZERO, IVec3::splat(16), 8, &|_| 0.00025, 1).shapes;
    for response in [WalkerResponse::Push, WalkerResponse::Ignore, WalkerResponse::Block] {
        let mut p = PhysicsEngine::default();
        let at = DVec3::new(-0.08, 0.08, -0.08);
        let body = p.insert_body(BodyKind::Dynamic, at, DQuat::IDENTITY, DVec3::ZERO, DVec3::ZERO, 0.0, 0.0);
        p.attach_voxel_shapes(body, id, &shapes, DVec3::ZERO, DQuat::IDENTITY, false, true);
        p.contacts.ensure_points(body, 1, &[(&shapes, DVec3::ZERO, DQuat::IDENTITY, [16; 3], false)], false, false, true);
        if response != WalkerResponse::Push {
            assert!(p.set_walker_response(body, response));
            p.replace_voxel_shapes(body, id, &shapes, false);
        }
        let mut walker = character(&mut p, -DVec3::X * 0.8);
        walker.state.input.move_xz = [1.0, 0.0];
        walker.state.input.speed = 1.5;
        for tick in 0..30 {
            step(&mut p, tick, &statics, &palette, body, id);
        }
        let settled = p.body_pose(body).unwrap().0;
        for tick in 30..94 {
            walk_step(&mut walker.state, &mut Floor(&p), DT);
            walker.sync_kinematic(&mut p.bodies, &p.origin);
            step(&mut p, tick, &statics, &palette, body, id);
        }
        let end = p.body_pose(body).unwrap().0;
        let shot = p.cast_dynamic_ray(DVec3::Y, DVec3::NEG_Y, 1.2, Some(walker.body));
        println!(
            "{response:?}: walker {:.3} m, cube moved {:.3} m along x, y {:.3} m, ray hit {}",
            walker.state.position.x,
            end.x - at.x,
            end.y,
            shot.is_some()
        );
        println!("movement after settling: {:.5} m", end.distance(settled));
        if response == WalkerResponse::Push {
            assert!(end.x - at.x > 0.4);
            continue;
        }
        assert!(end.distance(settled) < 0.005);
        assert!(end.y.abs() < 0.005);
        assert_eq!(shot.unwrap().3, Some(id));
        if response == WalkerResponse::Ignore {
            assert!((walker.state.position.x - 0.8).abs() < 1e-6);
        } else {
            assert!((-0.32..-0.26).contains(&walker.state.position.x));
            walker.state.input.move_xz[0] = -1.0;
            let x = walker.state.position.x;
            walk_step(&mut walker.state, &mut Floor(&p), DT);
            assert!(walker.state.position.x < x - 0.02);
        }
    }
}

#[test]
fn an_ignored_body_still_meets_a_moving_projectile() {
    let mut p = PhysicsEngine::default();
    p.gravity = Vector::ZERO;
    let target = p.insert_body(BodyKind::Dynamic, DVec3::ZERO, DQuat::IDENTITY, DVec3::ZERO, DVec3::ZERO, 0.0, 0.0);
    p.colliders.insert_with_parent(ColliderBuilder::cuboid(0.1, 0.1, 0.1), target, &mut p.bodies);
    assert!(p.set_walker_response(target, WalkerResponse::Ignore));
    let ball = p.insert_body(BodyKind::Dynamic, -DVec3::X * 0.25, DQuat::IDENTITY, DVec3::X * 3.0, DVec3::ZERO, 0.0, 0.0);
    p.colliders.insert_with_parent(ColliderBuilder::ball(0.06), ball, &mut p.bodies);
    let palette = Palette::new();
    let statics = StaticMatter::new(&palette);
    let empty = FxHashSet::default();
    for tick in 0..8 {
        p.step(DT, tick, &statics, &palette, &[], &empty, &empty, &[]);
    }
    assert!(p.bodies[target].linvel().x > 0.1);
}

#[test]
fn a_rotating_bar_hits_the_capsule_at_its_tip() {
    let run = |height: f64, spin: f64, moving: f64, walker_first: bool| -> Option<WalkerImpact> {
        let mut p = PhysicsEngine::default();
        p.gravity = Vector::ZERO;
        let walker = walker_first.then(|| character(&mut p, DVec3::ZERO));
        let at = DVec3::new(0.85, height, 0.0);
        let bar = p.insert_body(BodyKind::Dynamic, at, DQuat::IDENTITY, DVec3::ZERO, DVec3::Z * spin, 0.0, 0.0);
        p.colliders.insert_with_parent(ColliderBuilder::cuboid(0.95, 0.03, 0.05), bar, &mut p.bodies);
        assert!(p.set_walker_response(bar, WalkerResponse::Block));
        let mut walker = walker.unwrap_or_else(|| character(&mut p, DVec3::ZERO));
        walker.state.position.y -= moving * DT;
        walker.sync_kinematic(&mut p.bodies, &p.origin);
        let palette = Palette::new();
        let empty = FxHashSet::default();
        p.step(DT, 0, &StaticMatter::new(&palette), &palette, &[], &empty, &empty, &[]);
        p.walker_impact(&walker, bar)
    };
    for (moving, first) in [(0.0, false), (1.0, true)] {
        let hit = run(1.729, 4.0, moving, first).expect("spinning tip");
        println!("moving {moving}: {hit:?}");
        assert!(hit.point.distance(DVec3::Y * 1.7) < 0.01 && hit.normal.y < -0.99);
        assert!((hit.normal_speed - 3.4).abs() < 0.05);
        assert!((hit.closing_speed - (3.4 - moving)).abs() < 0.05 && hit.impulse > 0.0);
    }
    assert!(run(1.90, 4.0, 0.0, true).is_none());
    assert!(run(1.729, 0.0, 0.0, false).is_none());
    assert!(run(1.729, -4.0, 0.0, false).is_none());
}

#[test]
fn a_blocking_roller_still_rolls_downhill() {
    let run = |block| {
        let mut p = PhysicsEngine::default();
        let incline = DQuat::from_rotation_z(-15.0_f64.to_radians());
        let ramp = p.insert_body(BodyKind::Fixed, DVec3::ZERO, incline, DVec3::ZERO, DVec3::ZERO, 0.0, 0.0);
        p.colliders.insert_with_parent(ColliderBuilder::cuboid(2.0, 0.05, 1.0), ramp, &mut p.bodies);
        let at = incline * DVec3::Y * 0.21;
        let roll = DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2);
        let roller = p.insert_body(BodyKind::Dynamic, at, roll, DVec3::ZERO, DVec3::ZERO, 0.0, 0.0);
        p.colliders.insert_with_parent(ColliderBuilder::cylinder(0.75, 0.16), roller, &mut p.bodies);
        if block {
            assert!(p.set_walker_response(roller, WalkerResponse::Block));
        }
        let palette = Palette::new();
        let statics = StaticMatter::new(&palette);
        let empty = FxHashSet::default();
        for tick in 0..42 {
            p.step(DT, tick, &statics, &palette, &[], &empty, &empty, &[]);
        }
        let (end, _, _, spin, _) = p.body_pose(roller).unwrap();
        (end.x - at.x, spin.z)
    };
    let (free, blocking) = (run(false), run(true));
    println!("rolling 0.7 s on a 15 degree incline (m and rad/s), default {free:.3?}, blocking {blocking:.3?}");
    assert!(blocking.0 > 0.25 && blocking.1 < -3.0);
    assert!((free.0 - blocking.0).abs() < 0.001 && (free.1 - blocking.1).abs() < 0.01);
}

#[test]
fn a_falling_body_only_reports_an_impact_when_it_reaches_the_walker() {
    let mut p = PhysicsEngine::default();
    let walker = character(&mut p, DVec3::ZERO);
    let at = DVec3::new(0.0, 2.3, 0.0);
    let bar = p.insert_body(BodyKind::Dynamic, at, DQuat::IDENTITY, DVec3::ZERO, DVec3::ZERO, 0.0, 0.0);
    p.colliders.insert_with_parent(ColliderBuilder::cuboid(0.95, 0.1, 0.1), bar, &mut p.bodies);
    assert!(p.set_walker_response(bar, WalkerResponse::Block));
    let palette = Palette::new();
    let statics = StaticMatter::new(&palette);
    let empty = FxHashSet::default();
    for tick in 0..32 {
        p.step(DT, tick, &statics, &palette, &[], &empty, &empty, &[]);
        if let Some(hit) = p.walker_impact(&walker, bar) {
            println!("falling from 50 cm, step {tick}, hit {hit:?}");
            assert!((17..=21).contains(&tick));
            assert!((2.7..3.5).contains(&hit.normal_speed) && hit.impulse > 0.0);
            assert!(hit.point.distance(DVec3::Y * 1.7) < 0.03);
            return;
        }
    }
    panic!("falling body missed the walker");
}
