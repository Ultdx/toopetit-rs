//! Walkers of 50 degrees at most run over displaced cliffs in every direction, then let go: each lands, and can leave where it stands. The
//! bench the walker's rules for walls, lips and nooks were made on (`tp_physics::walker`, whose own tests hold them one by one).
//! And walkers over a pavement cut in slabs, which get across.

use glam::DVec3;
use tp_physics::{StaticCursor, WalkerQueries, WalkerState, sweep_box, walk_step, walker_area};
use tp_scene::{FsAssetSource, load_scene};
use tp_world::VoxelWorld;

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
