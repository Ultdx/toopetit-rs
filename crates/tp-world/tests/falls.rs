//! Walkers of 50 degrees at most run over displaced cliffs in every direction, then let go: each lands, and can leave where it stands. The
//! bench the walker's rules for walls, lips and nooks were made on (`tp_physics::walker`, whose own tests hold them one by one).
//! And walkers over a pavement cut in slabs, which get across.

use glam::DVec3;
use tp_physics::{StaticCursor, WalkerQueries, WalkerState, sweep_box, walk_step, walker_area};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::{Command, CommandOutcome, ModifyOp, ModifyShape, UndoMode, VoxelWorld};

struct Columns<'a>(StaticCursor<'a>);

impl WalkerQueries for Columns<'_> {
    fn area(&mut self, w: &WalkerState, dt: f64) -> bool {
        let (lo, hi) = walker_area(w, dt);
        self.0.prepare(lo, hi, true, |_| false, true);
        self.0.relief_only(lo, hi)
    }
    fn sweep_clear(&mut self, w: &WalkerState, axis: usize, d: f64) -> bool {
        let (lo, hi) = sweep_box(w, axis, d);
        self.0.clear(lo, hi)
    }
    fn ray(&mut self, o: DVec3, d: DVec3, length: f64, statics: bool) -> Option<f64> {
        statics.then(|| self.0.ray(o, d, length, false).map(|h| h.t)).flatten()
    }
}

fn env(name: &str, otherwise: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| otherwise.into())
}

/// `--ignored --nocapture`, `SCENES=<dir> SCENE=<id> AREA=<x0,z0,x1,z1> RUNS=<n> SEED=<n>`: two seconds and more a run, its columns made.
#[test]
#[ignore]
fn runs_over_cliffs() {
    let dir = env("SCENES", concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"));
    let scene = load_scene(&env("SCENE", "test-cliffs"), &FsAssetSource::new(dir)).unwrap();
    let area: Vec<f64> = env("AREA", "0,-14,36,14").split(',').map(|x| x.parse().unwrap()).collect();
    let runs: usize = env("RUNS", "60").parse().unwrap();
    let mut seed: u64 = env("SEED", "12345").parse().unwrap();
    let mut draw = || {
        seed = seed * 16807 % 2147483647;
        seed as f64 / 2147483647.0
    };
    let mut w = VoxelWorld::from_loaded_scene(&scene);
    let o = w.terrain.origin;
    let (mut stuck, mut hung) = (Vec::new(), Vec::new());
    for _ in 0..runs {
        let (x, z, way) = (area[0] + (area[2] - area[0]) * draw(), area[1] + (area[3] - area[1]) * draw(), draw() * std::f64::consts::TAU);
        let (c, s) = (way.cos(), way.sin());
        // (the columns along its run, 4 m to its sides)
        let cell = |v: f64, o: f64| ((v - o) / 0.64).floor() as i32;
        for cz in cell(z - 20.0, o.z)..=cell(z + 20.0, o.z) {
            for cx in cell(x - 20.0, o.x)..=cell(x + 20.0, o.x) {
                let (dx, dz) = (cx as f64 * 0.64 + 0.32 + o.x - x, cz as f64 * 0.64 + 0.32 + o.z - z);
                if (-4.0..20.0).contains(&(dx * c + dz * s)) && (dx * s - dz * c).abs() < 4.0 {
                    w.terrain.ensure_column(cx, cz, 0);
                }
            }
        }
        w.refresh_statics();
        let y = w.terrain.ground_height_m(x, z);
        if y < 0.5 {
            continue;
        }
        let mut columns = Columns(w.static_matter.cursor());
        let mut body = WalkerState::new(DVec3::new(x, y + 0.05, z), 0.22, 1.7, 0.35, 1.1);
        body.max_slope = 50f64.to_radians().tan();
        let mut go = |body: &mut WalkerState, way: [f64; 2], pace: f64, steps: usize| {
            (body.input.move_xz, body.input.speed) = (way, pace);
            for _ in 0..steps {
                walk_step(body, &mut columns, 1.0 / 60.0);
            }
        };
        go(&mut body, [c, s], 6.0, 200);
        go(&mut body, [0.0, 0.0], 0.0, 120);
        let at = body.position;
        if at.y < -3.0 {
            continue;
        }
        let farthest = (0..16)
            .map(|i| {
                let (mut b, a) = (body.clone(), i as f64 * std::f64::consts::TAU / 16.0);
                go(&mut b, [a.cos(), a.sin()], 4.2, 90);
                (b.position - at).with_y(0.0).length()
            })
            .fold(0.0, f64::max);
        if farthest < 0.6 {
            stuck.push(at);
        }
        // (the ground under its middle, 60 cm down at most: a cleft it stands across at worst)
        columns.area(&body, 1.0 / 60.0);
        if columns.ray(at + DVec3::Y * 0.3, DVec3::NEG_Y, 0.9, true).is_none() {
            hung.push(at);
        }
    }
    println!("{runs} runs: {} held where they are {stuck:.2?}, {} over nothing {hung:.2?}", stuck.len(), hung.len());
    assert!(stuck.is_empty() && hung.len() * 20 <= runs, "{} held, {} over nothing, of {runs}", stuck.len(), hung.len());
}

/// Ground cut in slabs is crossed at a walk and at a run, whichever way: over the pavement, the flagstones, the basalt's tops and the furrows of
/// `test-rocks`.
#[test]
fn a_cracked_ground_is_crossed() {
    let scene = load_scene("test-rocks", &FsAssetSource::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"))).unwrap();
    let mut w = VoxelWorld::from_loaded_scene(&scene);
    let o = w.terrain.origin;
    for (name, x, z) in [("pavement", 40.0, -34.0), ("flagstones", 40.0, 0.0), ("basalt", 42.0, 28.0), ("furrows", 45.0, -65.0)] {
        let cell = |v: f64, o: f64| ((v - o) / 0.64).floor() as i32;
        for cz in cell(z - 6.0, o.z)..=cell(z + 6.0, o.z) {
            for cx in cell(x - 6.0, o.x)..=cell(x + 6.0, o.x) {
                w.terrain.ensure_column(cx, cz, 0);
            }
        }
        w.refresh_statics();
        let mut columns = Columns(w.static_matter.cursor());
        let mut least = f64::INFINITY;
        for k in 0..16 {
            let (s, c) = (k as f64 * std::f64::consts::TAU / 16.0).sin_cos();
            let from = [x - 4.0 * c, z - 4.0 * s];
            let mut body = WalkerState::new(DVec3::new(from[0], w.terrain.ground_height_m(from[0], from[1]) + 0.3, from[1]), 0.22, 1.7, 0.35, 1.1);
            body.max_slope = 50f64.to_radians().tan();
            (body.input.move_xz, body.input.speed) = ([c, s], if k % 2 == 0 { 1.5 } else { 4.2 });
            let start = body.position;
            let steps = (8.0 / body.input.speed * 60.0) as usize;
            for _ in 0..steps {
                walk_step(&mut body, &mut columns, 1.0 / 60.0);
            }
            let gone = (body.position.x - start.x) * c + (body.position.z - start.z) * s;
            assert!(body.position.y > start.y - 2.0, "{name}: fell through at {:.2?}", body.position);
            least = least.min(gone / 8.0);
        }
        println!("{name}: {:.0} % of the way at least", 100.0 * least);
        assert!(least > 0.75, "{name}: held, {least:.2} of the way");
    }
}

/// A block of stone made over a walker that stands, higher than its head: left alone it stays on its floor, and it walks out whichever way it goes.
#[test]
fn a_walker_in_a_block_of_stone_walks_out() {
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-materials", &FsAssetSource::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"))).unwrap());
    w.terrain.active_radius_cols = 8;
    // (flat, and none of the scene's objects about)
    let (x, z) = (10.3, 10.3);
    w.terrain.preload_around(DVec3::new(x, 0.0, z), 0, 400);
    w.refresh_statics();
    let mut body = WalkerState::new(DVec3::new(x, w.terrain.ground_height_m(x, z) + 0.02, z), 0.22, 1.7, 0.35, 1.1);
    body.max_slope = 50f64.to_radians().tan();
    let walk = |w: &VoxelWorld, body: &mut WalkerState, way: [f64; 2], steps: usize| {
        let mut columns = Columns(w.static_matter.cursor());
        (body.input.move_xz, body.input.speed) = (way, 2.5);
        (0..steps).for_each(|_| walk_step(body, &mut columns, 1.0 / 60.0));
    };
    walk(&w, &mut body, [0.0; 2], 30);
    let floor = body.position;
    assert!(body.grounded && floor.y.abs() < 0.01, "it stands first, at {floor:.2}");
    // (where it goes with no block)
    let way = |k: usize| { let (s, c) = (k as f64 * std::f64::consts::FRAC_PI_4).sin_cos(); [c, s] };
    let free: Vec<WalkerState> = (0..8).map(|k| { let mut b = body.clone(); walk(&w, &mut b, way(k), 90); b }).collect();
    let stone = w.palette.material_index("limestone").unwrap();
    let block = ModifyShape::Box { min: [x - 1.0, floor.y, z - 1.0], max: [x + 1.0, floor.y + 2.1, z + 1.0] };
    let CommandOutcome::Modify(r) = w.apply_command(Command::ModifyVolume { shape: block, op: ModifyOp::Add, material: stone, only_materials: None, undo: UndoMode::None, targets: None }) else {
        panic!("refused")
    };
    assert!(r.cells_changed > 7_000_000, "{} cells of stone", r.cells_changed);
    w.refresh_statics();
    walk(&w, &mut body, [0.0; 2], 120);
    assert!(body.grounded && (body.position - floor).length() < 0.05, "left alone, from {floor:.2} to {:.2}", body.position);
    for (k, free) in free.iter().enumerate() {
        let mut out = body.clone();
        walk(&w, &mut out, way(k), 90);
        let gone = (out.position - floor).with_y(0.0).length();
        let apart = (out.position - free.position).length();
        assert!(gone > 3.5 && apart < 0.05 && out.grounded && free.grounded, "towards {:.1?}: at {:.2} from {floor:.2}, {:.2} without the block", way(k), out.position, free.position);
    }
}

/// One left in a room under a roof of a metre, or of three, comes back on its floor; one whose place is no more to stand at, on the ground there is over it.
#[test]
fn one_left_in_a_low_room_comes_back_in_it() {
    let mut w = VoxelWorld::from_loaded_scene(&load_scene("test-materials", &FsAssetSource::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenes"))).unwrap());
    w.terrain.active_radius_cols = 8;
    let stone = w.palette.material_index("limestone").unwrap();
    for (x, roof) in [(10.3, 1.0), (20.3, 3.0)] {
        let feet = DVec3::new(x, 0.01, 10.3);
        w.terrain.preload_around(feet, 0, 400);
        let cells = |w: &mut VoxelWorld, half: f64, top: f64, op: ModifyOp| {
            let shape = ModifyShape::Box { min: [feet.x - half, 0.0, feet.z - half], max: [feet.x + half, top, feet.z + half] };
            let made = w.apply_command(Command::ModifyVolume { shape, op, material: stone, only_materials: None, undo: UndoMode::None, targets: None });
            assert!(matches!(made, CommandOutcome::Modify(r) if r.cells_changed > 5_000_000));
        };
        cells(&mut w, 1.4, 2.2 + roof, ModifyOp::Add);
        cells(&mut w, 0.9, 2.2, ModifyOp::Remove);
        w.refresh_statics();
        let back = w.spawn_place(feet, 0.8, 4.0);
        assert!(back.is_some_and(|b| b.distance(feet) < 0.1), "left at {feet:.2} under {roof} m of stone, back at {back:.2?}");
        // (its room filled since)
        cells(&mut w, 0.9, 2.2, ModifyOp::Add);
        w.refresh_statics();
        let over = w.spawn_place(feet, 0.8, 4.0);
        assert!(over.is_some_and(|b| b.y > 0.0 && (b - feet).with_y(0.0).length() < 4.1), "its room filled, back at {over:.2?}");
    }
}
