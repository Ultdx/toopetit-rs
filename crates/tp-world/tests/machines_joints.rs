//! The joints of `test-machines` whose child is a rigid body (Rapier's joints with force-based motors), measured as the
//! oracle's `tests/kinematics-bench.mjs` measures them: three doors on hinges (two pushed against their stops at 1 s and 4 s,
//! one driven by its program), the six-axis arm sent to targets, then everything at rest.
//!
//! The oracle (Rapier 0.17): doors within their stops, hinges apart by 0.0 mm, the driven door within 0.01 deg of its
//! program's plateaus, the arm's tool 0.2 mm from its target, the scene asleep 3.7 s after the machines stop.

use std::path::Path;

use glam::DVec3;
use tp_physics::{MotorMode, TransformPose};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, VoxelWorld};

const DT: f64 = 1.0 / 60.0;

fn id_of(world: &VoxelWorld, name: &str) -> tp_physics::ObjectId {
    world.objects.iter().find(|(_, o)| o.name == name).map(|(id, _)| id).unwrap_or_else(|| panic!("no object {name}"))
}

fn pose_of(world: &VoxelWorld, name: Option<&str>) -> TransformPose {
    name.map_or(TransformPose::IDENTITY, |n| {
        let o = &world.objects[id_of(world, n)];
        TransformPose { p: o.position, q: o.rotation }
    })
}

/// A joint's coordinate now (degrees or metres) and the distance between its two ends of the pivot (metres).
fn joint_state(world: &VoxelWorld, id: &str) -> (f64, f64) {
    let j = world.machines.kinematic_joints.iter().find(|j| j.spec.id == id).unwrap();
    let pa = pose_of(world, j.spec.a.as_deref());
    let pb = pose_of(world, Some(&j.spec.b));
    let pivot = DVec3::from_array(j.spec.pivot.unwrap_or([0.0; 3]));
    let gap = (pb.p + pb.q * j.pivot_b - (pa.p + pa.q * pivot)).length();
    (j.measure(pa, pb) / j.unit, gap)
}

fn set_target(world: &mut VoxelWorld, id: &str, target: f64, drop_keys: bool) {
    if drop_keys {
        let j = world.machines.kinematic_joints.iter_mut().find(|j| j.spec.id == id).unwrap();
        if let Some(m) = j.spec.motor.as_mut() {
            m.keys = None;
        }
    }
    world.apply_command(Command::SetMotor { joint_id: id.to_string(), target: Some(target), aim: None, tone: None });
}

#[test]
fn test_machines_rigid_joints_hold_their_stops_follow_their_motors_and_rest() {
    let scenes_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    if !scenes_dir.is_dir() {
        eprintln!("oracle scenes not found: skipped");
        return;
    }
    let loaded = load_scene("test-machines", &FsAssetSource::new(scenes_dir)).unwrap();
    let mut world = VoxelWorld::from_loaded_scene(&loaded);
    assert_eq!(world.machines.rigid.len(), 9, "joints with a rigid child");
    // Start: one second.
    for _ in 0..60 {
        world.step(DT);
    }
    assert!(world.machines.rigid.iter().all(|l| l.built.is_some()), "every rigid joint built");
    // (their frames set from the rest poses: Rapier's coordinate is the joint's own, without a shift)
    for l in &world.machines.rigid {
        let b = l.built.unwrap();
        let j = &world.machines.kinematic_joints[l.joint];
        let joint = world.physics.impulse_joints.get(b.handle).unwrap();
        let (r1, r2) = (*world.physics.bodies[b.h1].rotation(), *world.physics.bodies[b.h2].rotation());
        let rapier = joint.data.as_revolute().unwrap().angle(&r1, &r2) as f64;
        let (own, _) = joint_state(&world, &j.spec.id);
        assert!((rapier - own * j.unit).abs() < 1e-3, "{}: Rapier's angle {rapier:.5} rad, its own {:.5}", j.spec.id, own * j.unit);
    }

    // Main run: the scene's programs, doors pushed at 1 s and 4 s after the start (60 N s at the free edge).
    let doors = ["hinge-0", "hinge-1", "hinge-2"];
    let limits: Vec<[f64; 2]> = doors
        .iter()
        .map(|d| world.machines.kinematic_joints.iter().find(|j| j.spec.id == *d).unwrap().spec.limits.unwrap())
        .collect();
    let push = |world: &mut VoxelWorld, door: &str, sign: f64| {
        let o = &world.objects[id_of(world, door)];
        let edge = o.position + o.rotation * DVec3::new(0.78, 1.0, 0.02);
        let h = o.body.unwrap();
        world.physics.apply_impulse_at_point(h, edge, DVec3::new(0.0, 0.0, 60.0 * sign));
    };
    let (mut lo, mut hi, mut over, mut gap) = ([f64::MAX; 3], [f64::MIN; 3], 0.0f64, 0.0f64);
    let mut motor_err = 0.0f64;
    for i in 0..600 {
        let t = i as f64 / 60.0;
        if i == 60 {
            push(&mut world, "door-0", 1.0);
            push(&mut world, "door-1", 1.0);
        }
        if i == 240 {
            push(&mut world, "door-0", -1.0);
            push(&mut world, "door-1", -1.0);
        }
        world.step(DT);
        for (k, d) in doors.iter().enumerate() {
            let (a, g) = joint_state(&world, d);
            lo[k] = lo[k].min(a);
            hi[k] = hi[k].max(a);
            over = over.max(a - limits[k][1]).max(limits[k][0] - a);
            gap = gap.max(g);
            // (the driven door at the plateaus of its program: 90 deg from 3 to 4 s, 0 deg from 7 to 8 s, modulo 8 s)
            let u = (t + 1.0) % 8.0;
            if k == 2 && (u > 3.2 && u < 4.0 || u > 7.2 && u < 8.0) {
                motor_err = motor_err.max((a - if u < 5.0 { 90.0 } else { 0.0 }).abs());
            }
        }
    }
    eprintln!(
        "doors: angles {:?}, over the stops {over:.2} deg, hinge gap {:.1} mm, driven door off its plateaus {motor_err:.3} deg",
        (0..3).map(|k| [(lo[k] * 10.0).round() / 10.0, (hi[k] * 10.0).round() / 10.0]).collect::<Vec<_>>(),
        gap * 1000.0
    );
    assert!(over < 1.0, "a door went {over:.2} deg past its stop");
    assert!(gap < 0.003, "a hinge came {:.1} mm apart", gap * 1000.0);
    assert!(lo[0] < -80.0 || hi[0] > 80.0, "door-0 pushed did not swing: {:?}", [lo[0], hi[0]]);
    assert!(hi[1] > 80.0, "door-1 pushed did not swing: {:?}", [lo[1], hi[1]]);
    assert!(motor_err < 1.0, "the driven door was {motor_err:.2} deg off its program");

    // The arm sent to targets (its program dropped), its wrist stopped; 6 s later, each joint at its target.
    let targets = [("robot-j1", 40.0), ("robot-j2", 30.0), ("robot-j3", 50.0), ("robot-j4", -20.0), ("robot-j5", 25.0)];
    for (j, t) in targets {
        set_target(&mut world, j, t, true);
    }
    set_target(&mut world, "robot-j6", 0.0, false);
    for _ in 0..360 {
        world.step(DT);
    }
    let mut arm_err = 0.0f64;
    let mut arm_gap = 0.0f64;
    for (j, t) in targets {
        let (a, g) = joint_state(&world, j);
        arm_err = arm_err.max((a - t).abs());
        arm_gap = arm_gap.max(g);
    }
    let wrist = &world.objects[id_of(&world, "robot-6")];
    eprintln!("arm: worst joint {arm_err:.3} deg off its target, joints apart {:.2} mm, wrist {:.3} rad/s", arm_gap * 1000.0, wrist.angular_velocity.length());
    assert!(arm_err < 0.05, "an arm joint stayed {arm_err:.3} deg off its target");
    assert!(arm_gap < 0.003, "an arm joint came {:.1} mm apart", arm_gap * 1000.0);

    // Stop: the velocity motors at 0, the driven door shut; then until the jointed bodies sleep.
    for j in world.machines.kinematic_joints.iter().filter(|j| !j.kinematic && j.spec.motor.as_ref().is_some_and(|m| m.mode == MotorMode::Velocity)).map(|j| j.spec.id.clone()).collect::<Vec<_>>() {
        set_target(&mut world, &j, 0.0, false);
    }
    set_target(&mut world, "hinge-2", 0.0, true);
    let jointed: Vec<_> = world.machines.rigid.iter().map(|l| l.b).collect();
    let mut asleep = None;
    for i in 0..900 {
        world.step(DT);
        let all = jointed.iter().all(|&o| world.objects[o].body.is_none_or(|h| world.physics.bodies.get(h).is_none_or(|rb| rb.is_sleeping())));
        if all {
            asleep = Some((i + 1) as f64 / 60.0);
            break;
        }
    }
    eprintln!("asleep after the stop: {asleep:?} s");
    assert!(asleep.is_some_and(|s| s < 8.0), "the jointed bodies never fell asleep");
}
