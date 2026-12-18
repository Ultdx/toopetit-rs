//! What a walker goes over without stopping (`crossing`): a stride onto a block, a step over a wall, at its pace, whichever way it comes; and what is left to
//! `walker_moves`, or to its feet. In worlds told by what is matter at each place.

use glam::DVec3;
use tp_physics::{Gesture, Medium, Traverse, WalkerQueries, WalkerState, walk_step};

const DT: f64 = 1.0 / 60.0;
const GIVEN: [Traverse; 2] = [
    Traverse { gesture: Gesture::StepOver, height: [0.35, 0.6], thick: [0.0, 0.4], pace: [0.0, 10.0] },
    Traverse { gesture: Gesture::Stride, height: [0.35, 0.6], thick: [0.4, f64::INFINITY], pace: [0.0, 10.0] },
];

struct World<F: Fn(f64, f64, f64) -> bool>(F);

impl<F: Fn(f64, f64, f64) -> bool> WalkerQueries for World<F> {
    fn area(&mut self, _: &WalkerState, _: f64) -> bool {
        false
    }
    fn sweep_clear(&mut self, _: &WalkerState, _: usize, _: f64) -> bool {
        false
    }
    fn ray(&mut self, o: DVec3, d: DVec3, length: f64, statics: bool) -> Option<f64> {
        (0..=(length / 0.01) as i32).map(|k| k as f64 * 0.01).find(|t| {
            let p = o + d * *t;
            statics && (self.0)(p.x, p.y, p.z)
        })
    }
}

/// A walker sent `way` at `pace` for `seconds` from 2.5 m before the middle of the world: where it is at each step, and what it was in, in turn.
fn walk(solid: impl Fn(f64, f64, f64) -> bool, way: [f64; 2], pace: f64, seconds: f64) -> (Vec<DVec3>, Vec<Medium>) {
    let mut w = WalkerState::new(DVec3::new(-2.5 * way[0], 0.02, -2.5 * way[1]), 0.22, 1.7, 0.35, 1.1);
    w.max_slope = 50f64.to_radians().tan();
    w.moves.hoist = Some(2.2);
    (w.moves.traverse[0], w.moves.traverse[1]) = (Some(GIVEN[0]), Some(GIVEN[1]));
    (w.input.move_xz, w.input.speed) = (way, pace);
    let mut q = World(solid);
    let (mut at, mut was) = (vec![w.position], Vec::new());
    for _ in 0..(seconds * 60.0) as usize {
        walk_step(&mut w, &mut q, DT);
        at.push(w.position);
        if was.last() != Some(&w.moves.medium) {
            was.push(w.moves.medium);
        }
    }
    (at, was)
}

const WAYS: [[f64; 2]; 3] = [[1.0, 0.0], [0.866, 0.5], [-0.866, 0.5]];

#[test]
fn it_strides_onto_a_block_and_steps_over_a_wall_without_stopping() {
    for (high, thick) in [0.4, 0.5, 0.6].into_iter().flat_map(|h| [0.05, 0.1, 0.2, 0.35, 3.0].map(|t| (h, t))) {
        for way in WAYS {
            for pace in [1.5, 3.0, 4.2, 6.0] {
                let s = way[0].signum();
                let wide = thick > 1.0;
                let solid = move |x: f64, y: f64, _: f64| y < 0.0 || (y < high && x * s >= 0.0 && x * s < if wide { 30.0 } else { thick });
                let seconds = 5.0 / pace;
                let (at, was) = walk(solid, way, pace, seconds);
                let what = format!("{high} m high, {thick} thick, {way:?} at {pace} m/s");
                assert!(was.contains(&Medium::Crossing) && !was.contains(&Medium::Hoisting), "{what}: {was:?}");
                let end = at.last().unwrap();
                assert!((end.y - if wide { high } else { 0.0 }).abs() < 0.03, "{what}: {end}");
                // (over the two metres about it, no more than a third of its pace lost)
                let gone = |p: &DVec3| p.x * way[0] + p.z * way[1];
                let steps = at.iter().filter(|p| (-1.0..1.0).contains(&gone(p))).count();
                let kept = 2.0 / pace / (steps as f64 * DT);
                assert!(kept > 0.66, "{what}: {kept:.2} of its pace kept");
                // (no leap: its height a curve)
                let most = at.windows(2).map(|p| (p[1].y - p[0].y).abs()).fold(0.0, f64::max);
                assert!(most < pace.max(1.5) * DT, "{what}: {most:.3} m up in a step");
            }
        }
    }
}

#[test]
fn what_is_not_for_it_is_left_to_the_rest() {
    let crossed = |solid: &dyn Fn(f64, f64, f64) -> bool, pace: f64| walk(solid, [1.0, 0.0], pace, 3.0).1.contains(&Medium::Crossing);
    for pace in [1.5, 4.2] {
        // (steps it walks up, walls for its hands, slopes it walks or not)
        for high in [0.2, 0.34, 0.8, 1.1, 3.0] {
            assert!(!crossed(&|x, y, _| y < 0.0 || (x > 0.0 && y < high), pace), "{high} m at {pace}");
        }
        for degrees in [25f64, 35.0, 45.0] {
            assert!(!crossed(&|x, y, _| y < (x * degrees.to_radians().tan()).clamp(0.0, 3.0), pace), "{degrees} degrees at {pace}");
        }
        // (no room over it, a wall on it, a fall behind it)
        assert!(!crossed(&|x, y, _| y < 0.0 || (x > 0.0 && (y < 0.5 || y > 2.0)), pace), "under a ceiling");
        assert!(!crossed(&|x, y, _| y < 0.0 || (x > 0.0 && y < 0.5) || (x > 0.5 && y < 3.0), pace), "a wall on it");
        assert!(!crossed(&|x, y, _| (y < 0.0 && x < 0.2) || y < -4.0 || (x > 0.0 && x < 0.2 && y < 0.5), pace), "a fall behind it");
    }
    // (asked nothing, or away: nothing)
    assert!(!crossed(&|x, y, _| y < 0.0 || (x > 0.0 && y < 0.5), 0.3));
}

#[test]
fn one_who_stands_against_it_begins_from_there() {
    let mut w = WalkerState::new(DVec3::new(-0.23, 0.02, 0.0), 0.22, 1.7, 0.35, 1.1);
    w.max_slope = 50f64.to_radians().tan();
    w.moves.traverse[0] = Some(GIVEN[1]);
    let mut q = World(|x: f64, y: f64, _: f64| y < 0.0 || (x > 0.0 && y < 0.5));
    (0..30).for_each(|_| walk_step(&mut w, &mut q, DT));
    (w.input.move_xz, w.input.speed) = ([1.0, 0.0], 4.2);
    let steps = (0..120).take_while(|_| { walk_step(&mut w, &mut q, DT); w.moves.medium == Medium::Crossing }).count();
    assert!((20..50).contains(&steps) && (w.position.y - 0.5).abs() < 0.02, "{steps} steps, at {}", w.position);
}
