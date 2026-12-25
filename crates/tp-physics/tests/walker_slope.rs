//! The steepest ground a walker walks up (`WalkerState::max_slope`): over reliefs given by a height at each place, as `walk_step` reads
//! the world's (rays against what is under them).

use glam::DVec3;
use tp_physics::{WalkerQueries, WalkerState, walk_step};

struct Relief<F: Fn(f64, f64) -> f64>(F);

impl<F: Fn(f64, f64) -> f64> WalkerQueries for Relief<F> {
    fn area(&mut self, _: &WalkerState, _: f64) -> bool {
        false
    }
    fn sweep_clear(&mut self, _: &WalkerState, _: usize, _: f64) -> bool {
        false
    }
    fn ray(&mut self, o: DVec3, d: DVec3, length: f64, statics: bool) -> Option<f64> {
        if !statics {
            return None;
        }
        (0..=(length / 0.005) as i32).map(|k| k as f64 * 0.005).find(|t| {
            let p = o + d * *t;
            p.y < (self.0)(p.x, p.z)
        })
    }
}

/// A walker's feet after `seconds` going `way` at 2.5 m/s, from (x, z); the steepest ground it climbs, in degrees.
fn walks(relief: impl Fn(f64, f64) -> f64, from: [f64; 2], way: [f64; 2], seconds: f64, most: Option<f64>) -> DVec3 {
    walks_up_to(relief, from, way, seconds, most).0
}

/// The same, and the highest it was.
fn walks_up_to(relief: impl Fn(f64, f64) -> f64, from: [f64; 2], way: [f64; 2], seconds: f64, most: Option<f64>) -> (DVec3, f64) {
    let y = relief(from[0], from[1]);
    let mut w = WalkerState::new(DVec3::new(from[0], y + 0.02, from[1]), 0.22, 1.7, 0.35, 1.1);
    w.max_slope = most.map_or(f64::INFINITY, |d: f64| d.to_radians().tan());
    w.input.move_xz = way;
    w.input.speed = 2.5;
    let mut q = Relief(relief);
    let mut top = f64::NEG_INFINITY;
    for _ in 0..(seconds * 60.0) as i32 {
        walk_step(&mut w, &mut q, 1.0 / 60.0);
        top = top.max(w.position.y);
    }
    (w.position, top)
}

const ASLANT: [f64; 2] = [0.6, 0.8];

#[test]
fn it_does_not_climb_a_wall_it_walks_along() {
    // (the side of a ravine, 62° at its foot then 79°, fluted)
    let wall = |x: f64, z: f64| {
        let d = x - 1.0 + 0.08 * (z * 11.0).sin();
        (d * 1.9).max((d - 0.35) * 5.0).clamp(0.0, 8.0)
    };
    let (_, free) = walks_up_to(wall, [0.0, 0.0], ASLANT, 8.0, None);
    let (held, top) = walks_up_to(wall, [0.0, 0.0], ASLANT, 8.0, Some(50.0));
    println!("8 s along a ravine: {free:.2} m up at most without a limit, {top:.2} m with 50°, {:.2} m along it", held.z);
    assert!(free > 1.2, "the walker the limit is for: {free:.2} m");
    assert!(top < 0.7, "{top:.2} m up the wall");
    assert!(held.z > 10.0, "it goes on along the wall: {:.2} m", held.z);
}

#[test]
fn steps_and_gentle_slopes_are_walked() {
    let curb = |x: f64, _: f64| if x > 1.0 { 0.3 } else { 0.0 };
    assert!((walks(curb, [0.0, 0.0], [1.0, 0.0], 2.0, Some(50.0)).y - 0.3).abs() < 0.01);
    let stairs = |x: f64, _: f64| ((x / 0.28).floor() * 0.17).clamp(0.0, 3.4);
    let up = walks(stairs, [-0.5, 0.0], [1.0, 0.0], 5.0, Some(50.0));
    assert!((up.y - 3.4).abs() < 0.01, "stairs: {up}");
    let hill = |x: f64, _: f64| x.max(0.0);
    let up = walks(hill, [0.5, 0.0], [1.0, 0.0], 3.0, Some(50.0));
    assert!(up.x > 7.0, "45°: {up}");
    let across = walks(|x, z| 0.8 * x + 0.02 * (9.0 * z).sin(), [0.0, 0.0], ASLANT, 3.0, Some(50.0));
    assert!(across.z > 5.0 && across.x > 4.0, "39° aslant: {across}");
}

#[test]
fn it_slides_down_what_is_too_steep() {
    let steep = |x: f64, _: f64| (x * 1.75).clamp(0.0, 9.0);
    let still = walks(steep, [3.0, 0.0], [0.0, 0.0], 3.0, Some(50.0));
    assert!(still.y < 1.0, "left on 60°: {still}");
    let up = walks(steep, [3.0, 0.0], [1.0, 0.0], 3.0, Some(50.0));
    assert!(up.y < 1.0, "climbing 60°: {up}");
    assert!((walks(steep, [3.0, 0.0], [0.0, 0.0], 3.0, None).x - 3.0).abs() < 1e-9, "without a limit it stays");
}

#[test]
fn it_stands_on_a_ledge() {
    // (45 cm of ledge between a wall and a drop; then the lip of a cliff)
    let ledge = |x: f64, _: f64| if x < 0.0 { -6.0 } else if x < 0.45 { 0.0 } else { 5.0 };
    let p = walks(ledge, [0.2, 0.0], [0.0, 0.0], 4.0, Some(50.0));
    assert!((p.x - 0.2).abs() < 0.01 && p.y.abs() < 0.03, "on the ledge: {p}");
    let p = walks(ledge, [0.2, 0.0], [0.0, 1.0], 2.0, Some(50.0));
    assert!(p.z > 4.5 && p.y.abs() < 0.03, "along the ledge: {p}");
    let lip = |x: f64, _: f64| if x < 0.0 { -6.0 } else { 0.0 };
    let p = walks(lip, [0.05, 0.0], [0.0, 0.0], 4.0, Some(50.0));
    assert!((p.x - 0.05).abs() < 0.01 && p.y.abs() < 0.03, "at the lip: {p}");
}

#[test]
fn it_falls_along_a_wall_to_its_foot() {
    // (off a ledge 6 m up, against the wall across a cleft of 1.2 m: 79°, its knobs a hand deep; keys held, then let go)
    let cleft = |x: f64, z: f64| {
        if x < 0.0 {
            6.0
        } else if x < 1.2 {
            0.0
        } else {
            ((x - 1.2) * 5.0 + 0.1 * ((z * 9.0).sin() * (x * 31.0).sin())).clamp(0.0, 12.0)
        }
    };
    for k in 0..24 {
        let a = -0.9 + 0.075 * k as f64;
        let mut w = WalkerState::new(DVec3::new(-1.0, 6.02, 0.37 * k as f64), 0.22, 1.7, 0.35, 1.1);
        w.max_slope = 50f64.to_radians().tan();
        (w.input.move_xz, w.input.speed) = ([a.cos(), a.sin()], 6.0);
        let mut q = Relief(cleft);
        for i in 0..300 {
            if i == 90 {
                w.input.move_xz = [0.0, 0.0];
            }
            walk_step(&mut w, &mut q, 1.0 / 60.0);
        }
        assert!(w.grounded && w.position.y < 0.6, "way {a:.2}: left at {:.2}", w.position);
    }
}

#[test]
fn it_slips_off_a_lip_under_the_edge_of_its_feet() {
    let at = |way: [f64; 2], seconds: f64| {
        let mut w = WalkerState::new(DVec3::new(-0.1, 0.0, 0.0), 0.22, 1.7, 0.35, 1.1);
        w.max_slope = 50f64.to_radians().tan();
        (w.grounded, w.input.move_xz, w.input.speed) = (true, way, 2.5);
        let mut q = Relief(|x: f64, _: f64| if x < 0.0 { -6.0 } else { 0.0 });
        for _ in 0..(seconds * 60.0) as i32 {
            walk_step(&mut w, &mut q, 1.0 / 60.0);
        }
        w.position
    };
    let p = at([0.0, 0.0], 3.0);
    assert!(p.y < -5.9, "its middle over the drop: {p}");
    let p = at([1.0, 0.0], 1.0);
    assert!(p.y.abs() < 0.03 && p.x > 1.0, "going back on it: {p}");
}

/// A pit 34 cm wide, narrower than its body, 30 cm deep, between blocks: let down into it, it leaves.
#[test]
fn it_leaves_a_nook_no_wider_than_itself() {
    struct Nook;
    impl WalkerQueries for Nook {
        fn area(&mut self, _: &WalkerState, _: f64) -> bool {
            false
        }
        fn sweep_clear(&mut self, _: &WalkerState, _: usize, _: f64) -> bool {
            false
        }
        fn ray(&mut self, o: DVec3, d: DVec3, length: f64, statics: bool) -> Option<f64> {
            // (four posts round it, as high as it, 34 cm apart, ways of 12 cm between their corners; the ground flat)
            let full = |p: DVec3| p.y < 0.0 || (p.y < 1.8 && p.x.abs().max(p.z.abs()) > 0.17 && p.x.abs().max(p.z.abs()) < 0.4 && (p.x.abs() - p.z.abs()).abs() > 0.06 && p.x.abs().min(p.z.abs()) > 0.06);
            if !statics {
                return None;
            }
            (0..=(length / 0.005) as i32).map(|k| k as f64 * 0.005).find(|t| full(o + d * *t))
        }
    }
    let mut w = WalkerState::new(DVec3::new(0.0, 0.02, 0.0), 0.22, 1.7, 0.35, 1.1);
    w.max_slope = 50f64.to_radians().tan();
    (w.input.move_xz, w.input.speed) = ([1.0, 0.0], 4.2);
    for _ in 0..240 {
        walk_step(&mut w, &mut Nook, 1.0 / 60.0);
    }
    assert!(w.position.x > 1.0, "held at {:.2}", w.position);
}

/// Sand put over a walker that stands, higher than a step: whole, or but for a corner of its footprint. It stays on its floor, walks out of it, and stands on the floor again once it is
/// taken away.
#[test]
fn it_stays_on_its_floor_when_buried() {
    struct Heap {
        /// The sand's sides (x, z), and its height.
        sand: Option<[f64; 5]>,
    }
    impl WalkerQueries for Heap {
        fn area(&mut self, _: &WalkerState, _: f64) -> bool {
            false
        }
        fn sweep_clear(&mut self, _: &WalkerState, _: usize, _: f64) -> bool {
            false
        }
        fn ray(&mut self, o: DVec3, d: DVec3, length: f64, statics: bool) -> Option<f64> {
            // (a slab one falls out of the world under, as a gallery's floor cut deep)
            let full = |p: DVec3| (p.y < 0.0 && p.y > -1.0) || self.sand.is_some_and(|[x0, x1, z0, z1, h]| p.y >= 0.0 && p.y < h && p.x > x0 && p.x < x1 && p.z > z0 && p.z < z1);
            statics.then(|| (0..=(length / 0.005) as i32).map(|k| k as f64 * 0.005).find(|t| full(o + d * *t))).flatten()
        }
    }
    for (what, sand) in [
        ("whole", [-0.8, 0.8, -0.8, 0.8, 1.0]),
        ("over its head", [-0.8, 0.8, -0.8, 0.8, 3.0]),
        ("but for a corner", [-0.1, 0.8, -0.1, 0.8, 1.0]),
        ("but for a side", [-0.1, 0.8, -0.8, 0.8, 1.0]),
    ] {
        let mut w = WalkerState::new(DVec3::new(0.0, 0.02, 0.0), 0.22, 1.7, 0.35, 1.1);
        w.max_slope = 50f64.to_radians().tan();
        let mut q = Heap { sand: None };
        let steps = |w: &mut WalkerState, q: &mut Heap, n: i32| (0..n).for_each(|_| walk_step(w, q, 1.0 / 60.0));
        steps(&mut w, &mut q, 30);
        assert!(w.grounded && w.position.y.abs() < 0.01, "{what}: it stands first, at {:.2}", w.position);
        let floor = w.position.y;
        q.sand = Some(sand);
        steps(&mut w, &mut q, 60);
        assert!(w.grounded && (w.position.y - floor).abs() < 0.02, "{what}: buried, at {:.2}", w.position);
        let mut out = w.clone();
        (out.input.move_xz, out.input.speed) = ([-1.0, 0.0], 2.5);
        steps(&mut out, &mut q, 60);
        assert!(out.grounded && out.position.x < -1.2 && out.position.y.abs() < 0.02, "{what}: walked out, at {:.2}", out.position);
        q.sand = None;
        w.input.move_xz = [1.0, 0.0];
        w.input.speed = 2.5;
        steps(&mut w, &mut q, 60);
        assert!(w.grounded && w.position.x > 2.0 && w.position.y.abs() < 0.02, "{what}: once it is gone, at {:.2}", w.position);
    }
}
