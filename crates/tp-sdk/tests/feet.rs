//! A character's feet on a slope (`footing`): each ankle as far over the ground under it as on level ground, standing whichever way it looks and walking;
//! as its clips have them on level ground, in the air, and for one that is not asked.

use std::path::Path;

use glam::DVec3;
use serde_json::json;
use tp_scene::{FsAssetSource, load_scene};
use tp_sdk::game::character::{CharacterController, character_state};
use tp_sdk::game::characters::spawn_character;
use tp_sdk::game::input::Controls;
use tp_world::{FIXED_DT, VoxelWorld};

/// The shore's land made a plane that rises by `slope` along x (low enough for its terrain, 10 m high, to hold it), a character standing at its middle.
fn on(slope: f64, footing: bool) -> (VoxelWorld, CharacterController) {
    let source = FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
    let mut loaded = load_scene("test-shore", &source).unwrap();
    let d = &mut loaded.description;
    (d.water, d.objects) = (None, d.objects.drain(..1).collect());
    let map = &mut d.terrain.as_mut().unwrap().generator.params["heightmap"];
    let [nx, nz] = [0, 1].map(|k| map["size"][k].as_i64().unwrap());
    map["heights"] = (0..nx * nz).map(|k| json!(((5.0 + slope * ((k % nx) as f64 * 4.0 - 40.0)).clamp(0.5, 60.0) * 100.0).round())).collect::<Vec<_>>().into();
    let mut w = VoxelWorld::from_loaded_scene(&loaded);
    let at = DVec3::new(0.0, w.terrain.ground_height_m(0.0, 0.0), 0.0);
    w.focus = at;
    w.terrain.preload_around(at, 0, 64);
    spawn_character(&mut w, "hero", "human", Some("idle"), at + DVec3::Y * 0.05, 0.0).unwrap();
    let mut ctl = CharacterController::new("hero");
    ctl.footing = footing;
    (w, ctl)
}

fn run(w: &mut VoxelWorld, ctl: &mut CharacterController, c: &Controls, seconds: f64) {
    for _ in 0..(seconds * 60.0) as i32 {
        ctl.before_step(w, c).unwrap();
        w.step(FIXED_DT);
        ctl.after_step(w);
        w.focus = character_state(w, "hero").unwrap().feet;
    }
}

/// How high over the ground under it each ankle is (m), left then right. (Its ankles, not its cells: this model's feet are in its shins' parts.)
fn ankles(w: &VoxelWorld) -> [f64; 2] {
    let a = w.model_actors.list.iter().find(|a| a.id == "hero").unwrap();
    let at = a.ankles();
    [0, 1].map(|k| at[k].y - w.terrain.ground_height_m(at[k].x, at[k].z))
}

#[test]
fn its_feet_are_on_the_slope_it_stands_on() {
    let stood = |slope: f64, yaw: f64, footing: bool| {
        let (mut w, mut ctl) = on(slope, footing);
        run(&mut w, &mut ctl, &Controls::default(), 0.5);
        run(&mut w, &mut ctl, &Controls { forward: 1.0, yaw: yaw.to_radians(), slow: true, ..Default::default() }, 0.4);
        run(&mut w, &mut ctl, &Controls::default(), 1.5);
        ankles(&w)
    };
    for yaw in [90.0f64, 0.0, 270.0, 30.0] {
        let level = stood(0.0, yaw, false);
        for slope in [0.25, 0.6, 0.9] {
            let [bare, put] = [false, true].map(|footing| {
                let g = stood(slope, yaw, footing);
                [0, 1].map(|k| g[k] - level[k])
            });
            println!("a slope of {slope}, looking to {yaw}: {bare:.3?} m over it as its clip has them, {put:.3?} put on it");
            assert!(put.iter().all(|g| g.abs() < 0.025), "a slope of {slope}, looking to {yaw}: {put:?} (its clip's: {bare:?})");
        }
    }
}

#[test]
fn its_feet_come_down_to_the_slope_it_walks_on() {
    // (the lower foot of the two at each step: the one it stands on)
    let walked = |slope: f64, yaw: f64, footing: bool| {
        let (mut w, mut ctl) = on(slope, footing);
        run(&mut w, &mut ctl, &Controls::default(), 0.5);
        let c = Controls { forward: 1.0, yaw: yaw.to_radians(), slow: true, ..Default::default() };
        run(&mut w, &mut ctl, &c, 0.5);
        let (mut least, mut most) = (f64::INFINITY, f64::NEG_INFINITY);
        for _ in 0..120 {
            run(&mut w, &mut ctl, &c, 1.01 / 60.0);
            let g = ankles(&w);
            (least, most) = (least.min(g[0].min(g[1])), most.max(g[0].min(g[1])));
        }
        [least, most]
    };
    for yaw in [90.0, 270.0, 0.0] {
        let level = walked(0.0, yaw, false);
        let [bare, put] = [false, true].map(|footing| walked(0.5, yaw, footing));
        let off = |g: [f64; 2]| (g[0] - level[0]).abs().max((g[1] - level[1]).abs());
        println!("walking to {yaw} on a slope of 0.5: the ankle it stands on {level:.3?} m over level ground, {bare:.3?} as its clips have it, {put:.3?} put on it");
        assert!(off(put) < 0.04 && off(put) < off(bare), "to {yaw}: {put:?}, {bare:?}, on level ground {level:?}");
    }
}

#[test]
fn running_its_foot_on_the_ground_is_put_on_the_slope() {
    let ran = |slope: f64, yaw: f64, footing: bool| {
        let (mut w, mut ctl) = on(slope, footing);
        run(&mut w, &mut ctl, &Controls::default(), 0.5);
        let c = Controls { forward: 1.0, yaw: yaw.to_radians(), ..Default::default() };
        run(&mut w, &mut ctl, &c, 0.6);
        // (in the middle of each step, where the feet cross: the ankle of the one it stands on, the lower)
        let (mut sum, mut n, from) = (0.0, 0.0, character_state(&w, "hero").unwrap().feet);
        let mut was = from;
        for _ in 0..90 {
            run(&mut w, &mut ctl, &c, 1.01 / 60.0);
            let now = character_state(&w, "hero").unwrap().feet;
            let way = (now - was).with_y(0.0).normalize_or_zero();
            was = now;
            let at = w.model_actors.list.iter().find(|a| a.id == "hero").unwrap().ankles();
            if (at[0] - at[1]).dot(way).abs() < 0.06 {
                let g = ankles(&w);
                (sum, n) = (sum + g[0].min(g[1]), n + 1.0);
            }
        }
        assert!(n >= 3.0, "{n} steps");
        (sum / n, (character_state(&w, "hero").unwrap().feet - from).with_y(0.0).length() / 1.5)
    };
    // (across a slope of 20 degrees, and up and down one: a run of 4 m/s and more)
    for yaw in [0.0, 90.0, 270.0] {
        let (level, speed) = ran(0.0, yaw, false);
        let [(bare, _), (put, _)] = [false, true].map(|footing| ran(0.364, yaw, footing));
        println!("running to {yaw} at {speed:.1} m/s on 20 degrees: the ankle it stands on {level:.3} m over level ground, {bare:.3} as its clips have it, {put:.3} put on it");
        assert!(speed > 3.8, "{speed} m/s");
        assert!((put - level).abs() < 0.03 && (put - level).abs() <= (bare - level).abs() + 0.005, "to {yaw}: {put} put, {bare} bare, {level} on level ground");
    }
}

/// What it is drawn by on a slope: where its walker is, though its height is eased (no lag behind it, going up or down), and at once in a jump.
#[test]
fn an_eased_height_lags_behind_no_slope_nor_jump() {
    let off = |w: &VoxelWorld| {
        let a = w.model_actors.list.iter().find(|a| a.id == "hero").unwrap();
        a.drawn_at().y - a.p[1]
    };
    for (yaw, slope) in [(90.0f64, 0.4), (270.0, 0.4)] {
        let (mut w, mut ctl) = on(slope, true);
        run(&mut w, &mut ctl, &Controls::default(), 0.5);
        let c = Controls { forward: 1.0, yaw: yaw.to_radians(), ..Default::default() };
        run(&mut w, &mut ctl, &c, 0.8);
        let mut most = 0.0f64;
        for _ in 0..30 {
            run(&mut w, &mut ctl, &c, 1.01 / 60.0);
            most = most.max(off(&w).abs());
        }
        println!("to {yaw} on a slope of {slope}: {most:.3} m from its walker at most");
        assert!(most < 0.03, "to {yaw}: {most}");
    }
    let (mut w, mut ctl) = on(0.0, true);
    run(&mut w, &mut ctl, &Controls::default(), 0.5);
    let mut high = 0.0f64;
    for _ in 0..40 {
        run(&mut w, &mut ctl, &Controls { jump: true, ..Default::default() }, 1.01 / 60.0);
        if !character_state(&w, "hero").unwrap().grounded {
            high = high.max(off(&w).abs());
        }
    }
    assert!(high < 0.02, "in the air: {high}");
}

#[test]
fn on_level_ground_and_unasked_its_clips_are_left_as_they_are() {
    let parts = |footing: bool, slope: f64| {
        let (mut w, mut ctl) = on(slope, footing);
        run(&mut w, &mut ctl, &Controls::default(), 1.0);
        let a = w.model_actors.list.iter().find(|a| a.id == "hero").unwrap();
        (a.parts.iter().map(|&p| (w.objects[p].position, w.objects[p].rotation)).collect::<Vec<_>>(), character_state(&w, "hero").unwrap().feet)
    };
    let (put, bare) = (parts(true, 0.0), parts(false, 0.0));
    assert_eq!(put.1, bare.1);
    for (a, b) in put.0.iter().zip(&bare.0) {
        assert!(a.0.distance(b.0) < 0.012, "{} and {}", a.0, b.0);
    }
    // (its root stays where its walker has it: what it walks, hits and is told by does not change)
    assert_eq!(parts(true, 0.6).1, parts(false, 0.6).1);
}

/// A run over 25 cm slabs, level, up and down. Subtract the grade to measure the motion that the step adds to the clip.
#[test]
fn running_over_shallow_steps_keeps_the_hips_and_legs_steady() {
    let source = FsAssetSource::new(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes")));
    let mut scene = load_scene("test-shore", &source).unwrap();
    let d = &mut scene.description;
    (d.actors, d.water, d.terrain) = (None, None, None);
    let slab = d.objects[0].clone();
    let peak = |heights: &[[f64; 5]]| {
        [0, 1, 2, 3, 4].map(|i| heights.windows(3).map(|w| (w[2][i] - 2.0 * w[1][i] + w[0][i]).abs()).fold(0.0, f64::max))
    };
    let mut sample = |rise: f64, rewind: bool| {
        scene.description.objects = (-5..=36).map(|k| {
            let mut s = slab.clone();
            s.id = format!("slab-{k}");
            s.dims = Some([25, 20, 200]);
            s.position = [k as f64 * 0.25, k as f64 * rise - 0.2, -1.0];
            s
        }).collect();
        let mut world = VoxelWorld::from_loaded_scene(&scene);
        world.focus = DVec3::ZERO;
        world.refresh_statics();
        spawn_character(&mut world, "hero", "human", Some("idle"), DVec3::Y * 0.1, 90.0).unwrap();
        let mut ctl = CharacterController::new("hero");
        ctl.paces.run = 4.5;
        run(&mut world, &mut ctl, &Controls::default(), 0.5);
        let c = Controls { forward: 1.0, yaw: std::f64::consts::FRAC_PI_2, ..Default::default() };
        // Keep the clip at its authored cadence. The test model has no pace metadata.
        run(&mut world, &mut ctl, &c, FIXED_DT);
        world.model_actors.list[0].speed = 1.0;
        run(&mut world, &mut ctl, &c, 23.0 * FIXED_DT);
        let a = &world.model_actors.list[0];
        let parts = ["hips", "legR"].map(|name| a.parts[a.part_index(name).unwrap()]);
        let start = a.p[0];
        let mut heights = Vec::with_capacity(82);
        for _ in 0..82 {
            run(&mut world, &mut ctl, &c, FIXED_DT);
            let a = &world.model_actors.list[0];
            let [hips, leg] = parts.map(|i| {
                let o = &world.objects[i];
                o.position + o.rotation * (o.volume.dims.as_dvec3() * 0.005)
            });
            // The test model has no separate foot part. Track its ankle and the centres of the two rigid parts.
            let points = [DVec3::from_array(a.p), a.drawn_at(), hips, leg, a.ankles()[1]];
            heights.push(points.map(|p| (p.y - p.x * rise / 0.25) * 1000.0));
            if rewind {
                world.model_actors.list[0].poses_at(world.tick as f64 - 6.5).unwrap();
            }
        }
        let speed = (world.model_actors.list[0].p[0] - start) / (82.0 * FIXED_DT);
        assert!(speed > 4.45, "grade {}: {speed} m/s", rise / 0.25);
        let peaks = peak(&heights);
        println!("grade {:.2}, peak second differences in mm (walker, eased, hips, right shin and ankle): {peaks:.2?}", rise / 0.25);
        heights
    };
    let [flat, up, down] = [0.0, 0.05, -0.05].map(|rise| sample(rise, false));
    // A hit test that poses the actor several frames in the past must not change its next support.
    let rewound = sample(0.05, true);
    for (a, b) in up.iter().zip(&rewound) {
        assert_eq!(a, b);
    }
    for grade in [up, down] {
        // Subtract the same frame on level ground. The clip has sharp changes of its own at its keyframes.
        let delta: Vec<_> = grade.iter().zip(&flat).map(|(a, b)| std::array::from_fn(|i| a[i] - b[i])).collect();
        let [walker, eased, hips, shin, ankle] = peak(&delta);
        println!("extra motion in mm: walker {walker:.2}, eased {eased:.2}, hips {hips:.2}, shin {shin:.2}, ankle {ankle:.2}");
        assert!((walker - 50.0).abs() < 1.0 && eased < 7.0);
        assert!(peak(&grade)[2] <= peak(&flat)[2] + 5.0, "hips: {:?}", peak(&grade));
        assert!(hips < 12.0 && shin < 20.0 && ankle < 20.0, "extra motion: {:?}", peak(&delta));
    }
}
