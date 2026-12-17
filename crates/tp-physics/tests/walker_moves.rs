//! A walker off the ground it walks on (`walker_moves`): over a ledge, up a wall, in water; in worlds told by what is matter at each place, read by
//! rays as the world's are.

use glam::DVec3;
use tp_physics::{Climb, Medium, Swim, WalkerQueries, WalkerState, walk_step};

const DT: f64 = 1.0 / 60.0;
const SWIM: Swim = Swim { depth: 1.25, surface: 1.3, under: 1.1, sprint: 2.0 };

struct World<F: Fn(f64, f64, f64) -> bool>(F);

impl<F: Fn(f64, f64, f64) -> bool> WalkerQueries for World<F> {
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
        (0..=(length / 0.01) as i32).map(|k| k as f64 * 0.01).find(|t| {
            let p = o + d * *t;
            (self.0)(p.x, p.y, p.z)
        })
    }
}

struct Walk<F: Fn(f64, f64, f64) -> bool> {
    w: WalkerState,
    q: World<F>,
    /// Each medium it was in, in turn.
    was: Vec<Medium>,
    time: f64,
    water: Option<Swell>,
}

impl<F: Fn(f64, f64, f64) -> bool> Walk<F> {
    fn new(solid: F, at: [f64; 3]) -> Self {
        let mut w = WalkerState::new(DVec3::from_array(at), 0.22, 1.7, 0.35, 1.1);
        w.max_slope = 50f64.to_radians().tan();
        Self { w, q: World(solid), was: Vec::new(), time: 0.0, water: None }
    }

    fn go(&mut self, way: [f64; 2], speed: f64) -> &mut Self {
        (self.w.input.move_xz, self.w.input.speed) = (way, speed);
        self
    }

    fn step(&mut self) {
        self.time += DT;
        self.w.moves.water = self.water.map(|f| f(self.time));
        let before = self.w.position;
        walk_step(&mut self.w, &mut self.q, DT);
        if self.was.last() != Some(&self.w.moves.medium) {
            self.was.push(self.w.moves.medium);
        }
        // (its middle never in the rock, and no leap)
        let p = self.w.position;
        assert!(!(self.q.0)(p.x, p.y + 0.5, p.z) && !(self.q.0)(p.x, p.y + 1.2, p.z), "within the rock at {p}, {:?}", self.was);
        assert!((p - before).length() < 0.4, "from {before} to {p}, {:?}", self.was);
    }

    fn run(&mut self, seconds: f64) -> DVec3 {
        (0..(seconds * 60.0).round() as i32).for_each(|_| self.step());
        self.w.position
    }
}

/// How high the water is at a time.
type Swell = fn(f64) -> f64;

/// The ground at 0, and a block from x = 2 on, `high`.
fn block(high: f64) -> impl Fn(f64, f64, f64) -> bool {
    move |x, y, _| y < 0.0 || (x > 2.0 && y < high)
}

#[test]
fn it_hauls_itself_up_a_ledge_it_walks_against() {
    for high in [0.5, 1.0, 1.5, 2.1] {
        for way in [[1.0, 0.0], [0.9, 0.436]] {
            let mut a = Walk::new(block(high), [0.0, 0.02, 0.0]);
            a.w.moves.hoist = Some(2.2);
            let p = a.go(way, 2.5).run(4.0);
            assert!((p.y - high).abs() < 0.02 && p.x > 2.2 && a.w.grounded, "{high} m high, {way:?}: at {p}, {:?}", a.was);
            assert_eq!(a.was.iter().filter(|m| **m == Medium::Hoisting).count(), 1);
            assert!(!a.was.contains(&Medium::Climbing) && a.w.moves.medium == Medium::Ground);
        }
    }
    // (what it steps over it goes on stepping over; what is too high for it stops it, as does every ledge for one who may not)
    for (high, hoist) in [(0.3, Some(2.2)), (2.5, Some(2.2)), (1.0, None)] {
        let mut a = Walk::new(block(high), [0.0, 0.02, 0.0]);
        a.w.moves.hoist = hoist;
        let p = a.go([1.0, 0.0], 2.5).run(4.0);
        assert!(!a.was.contains(&Medium::Hoisting) && (p.x > 2.0) == (high < 0.35), "{high} m high: at {p}, {:?}", a.was);
    }
}

/// What it does not step over it hauls itself onto, at every height: some of them, just over its step, stopped it for good.
#[test]
fn no_height_of_step_stops_it() {
    let mut stopped = Vec::new();
    for cm in 1..=215 {
        let high = cm as f64 * 0.01;
        // (its feet a little over or under the ground, as they are in a world)
        for feet in [0.02, -0.006] {
            for way in [[1.0, 0.0], [0.9, 0.436]] {
                let mut a = Walk::new(block(high), [1.0, feet, 0.0]);
                a.w.moves.hoist = Some(2.2);
                let p = a.go(way, 2.5).run(4.0);
                if (p.y - high).abs() > 0.02 || p.x < 2.2 {
                    stopped.push(cm);
                }
            }
        }
    }
    assert!(stopped.is_empty(), "stopped by steps of (cm) {stopped:?}");
}

/// Bumps of rock, flat on top and steep all around: on their sides it went a step on and was put back by the next, without end, its top some centimetres
/// over its feet.
#[test]
fn no_bump_it_could_stand_on_stops_it() {
    let mut stopped = Vec::new();
    for cm in (20..=120).step_by(2) {
        for wide in [0.5, 0.8, 1.2, 2.0] {
            for off in [0.0, 0.1] {
                let bump = move |x: f64, y: f64, z: f64| {
                    let d = ((x - 3.0).powi(2) + z * z).sqrt() / wide;
                    y < 0.0 || (d < 1.0 && y < cm as f64 * 0.01 * (1.0 - d.powi(6)))
                };
                let mut a = Walk::new(bump, [0.0, 0.02, off]);
                a.w.moves.hoist = Some(2.2);
                let p = a.go([1.0, 0.0], 2.5).run(5.0);
                if p.x < 3.0 {
                    stopped.push((cm, wide, off));
                }
            }
        }
    }
    assert!(stopped.is_empty(), "stopped by bumps (cm high, m wide, m beside its middle) {stopped:?}");
}

/// The corner of a block before one of its shoulders: it goes by it, or over it, at whatever height and however much of it there is.
#[test]
fn no_corner_before_a_shoulder_stops_it() {
    let mut stopped = Vec::new();
    for high in [0.42, 0.6, 0.95, 1.8, 3.0] {
        for edge in [-0.05, 0.0, 0.05, 0.1, 0.15, 0.2, 0.3] {
            for side in [-1.0, 1.0] {
                // (its edge so far beside the middle of who comes; then the same in a passage too narrow to go by it)
                for closed in [false, true] {
                    let solid = move |x: f64, y: f64, z: f64| y < 0.0 || x > 2.0 && side * z > edge && y < high || closed && side * z < -0.3 && y < 4.0;
                    let mut a = Walk::new(solid, [0.0, 0.02, 0.0]);
                    a.w.moves.hoist = Some(2.2);
                    let p = a.go([1.0, 0.0], 2.5).run(5.0);
                    // (what is too high and leaves no room stops it, as it should)
                    if p.x < 2.5 && !(high > 2.2 && (closed || edge < 0.0)) {
                        stopped.push((high, edge, side, closed));
                    }
                }
            }
        }
    }
    assert!(stopped.is_empty(), "stopped by corners (m high, m beside its middle, side, closed) {stopped:?}");
}

/// It does not go by a corner over the edge of what it stands on.
#[test]
fn a_corner_by_a_drop_is_not_gone_by() {
    let solid = |x: f64, y: f64, z: f64| y < 0.0 && z > -0.25 || x > 2.0 && z > 0.1 && y < 3.0;
    let mut a = Walk::new(solid, [0.0, 0.02, 0.0]);
    a.w.moves.hoist = Some(2.2);
    let p = a.go([1.0, 0.0], 2.5).run(3.0);
    assert!(p.y > -0.05, "fell: {p}");
}

/// A slope too steep to walk up, the same all the way, has no place to haul itself onto.
/// A rim too thin to stand on, with ground behind it: gone over, whatever its height within what it hauls itself onto.
#[test]
fn a_rim_too_thin_to_stand_on_is_gone_over() {
    for (high, thick, behind) in [(0.41, 0.14, -0.15), (0.6, 0.1, 0.0), (1.2, 0.08, 0.1), (1.2, 0.2, -0.4)] {
        let rim = move |x: f64, y: f64, _: f64| y < if x < 2.0 { 0.0 } else if x < 2.0 + thick { high } else { behind };
        let mut a = Walk::new(rim, [1.0, 0.02, 0.0]);
        a.w.moves.hoist = Some(2.2);
        let p = a.go([1.0, 0.0], 2.5).run(4.0);
        assert!(p.x > 3.0 && (p.y - behind).abs() < 0.02, "{high} m high, {thick} thick, {behind} behind it: at {p}, {:?}", a.was);
    }
    // (not where what it would go over is too high, nor by a gap narrower than it, nor over a fall)
    let high = |x: f64, y: f64, _: f64| y < 0.0 || (x > 2.0 && x < 2.1 && y < 3.0);
    let gap = |x: f64, y: f64, z: f64| y < 0.0 || (x > 2.0 && x < 2.1 && y < 3.0 && (y < 0.6 || y > 2.6 || z.abs() > 0.15));
    let fall = |x: f64, y: f64, _: f64| (y < 0.0 && x < 2.1) || (x > 2.0 && x < 2.1 && y < 0.6);
    let held = |p: DVec3, was: &[Medium]| assert!(p.x < 2.0 && !was.contains(&Medium::Hoisting), "at {p}, {was:?}");
    let mut a = Walk::new(high, [1.0, 0.02, 0.0]);
    a.w.moves.hoist = Some(2.2);
    held(a.go([1.0, 0.0], 2.5).run(4.0), &a.was);
    let mut a = Walk::new(gap, [1.0, 0.02, 0.0]);
    a.w.moves.hoist = Some(2.2);
    held(a.go([1.0, 0.0], 2.5).run(4.0), &a.was);
    let mut a = Walk::new(fall, [1.0, 0.02, 0.0]);
    a.w.moves.hoist = Some(2.2);
    held(a.go([1.0, 0.0], 2.5).run(4.0), &a.was);
}

/// A post, however thin and wherever it stands before the body, is gone by, never through, with a haul or without, whatever the way and the pace.
#[test]
fn no_post_is_walked_through() {
    for thick in [0.06, 0.08, 0.1, 0.12, 0.14] {
        for k in -11..=11 {
            for way in [[1.0, 0.0], [0.0, 1.0], [0.707, 0.707], [0.94, 0.34]] {
                for (speed, hoist) in [(1.5, None), (4.2, None), (4.2, Some(2.2)), (6.0, Some(2.2))] {
                    let beside = k as f64 * 0.02;
                    // (the post about the middle of the world, the walker coming from 1.5 m)
                    let post = move |x: f64, z: f64| x.abs() < thick / 2.0 && z.abs() < thick / 2.0;
                    let from = [-1.5 * way[0] - beside * way[1], 0.02, -1.5 * way[1] + beside * way[0]];
                    let mut a = Walk::new(move |x, y, z| y < 0.0 || (y < 2.5 && post(x, z)), from);
                    a.w.moves.hoist = hoist;
                    a.go(way, speed);
                    let mut near = f64::INFINITY;
                    for _ in 0..180 {
                        a.step();
                        let p = a.w.position;
                        near = near.min((p.x.abs() - thick / 2.0).max(p.z.abs() - thick / 2.0));
                    }
                    let gone = a.w.position.x * way[0] + a.w.position.z * way[1];
                    let what = format!("{thick} m, {beside:.2} beside, {way:?} at {speed}, {hoist:?}");
                    assert!(near > 0.1, "{what}: its middle {near:.3} m from the post");
                    assert!(gone > 0.5, "{what}: held at {}", a.w.position);
                }
            }
        }
    }
}

/// What it hauls itself onto is told from the ground it left: 2.2 m is 2.2 m, whether it jumps or not, and for a wall it cannot stand on too.
#[test]
fn a_jump_takes_it_no_higher_than_it_hauls_itself() {
    for thick in [0.1, 1.0] {
        for (high, over) in [(1.0, true), (2.1, true), (2.2, true), (2.3, false), (2.6, false), (3.0, false)] {
            for jumps in [false, true] {
                let mut a = Walk::new(move |x, y, _| y < 0.0 || (x > 2.0 && x < 2.0 + thick && y < high), [0.0, 0.02, 0.0]);
                a.w.moves.hoist = Some(2.2);
                a.go([1.0, 0.0], 2.5);
                for k in 0..360 {
                    a.w.input.jump = jumps && k % 2 == 0;
                    a.step();
                }
                let p = a.w.position;
                assert_eq!(p.x > 2.0 + thick, over, "{high} m high, {thick} thick, jumping {jumps}: at {p}, {:?}", a.was);
            }
        }
    }
}

/// A wall no thicker than a few cells: gone over from the ground within its haul, and from where it climbed to over that.
#[test]
fn no_wall_is_too_thin_to_go_over() {
    for thick in [0.02, 0.04, 0.08, 0.15, 0.3] {
        for high in [0.4, 0.5, 1.1, 1.7, 2.15, 2.4, 3.0] {
            let wall = move |x: f64, y: f64, _: f64| y < 0.0 || (x > 2.0 && x < 2.0 + thick && y < high);
            let mut a = Walk::new(wall, [1.0, 0.02, 0.0]);
            (a.w.moves.hoist, a.w.moves.climb) = (Some(2.2), Some(Climb { pace: 0.9, most: 2.3 }));
            let p = a.go([1.0, 0.0], 2.5).run(6.0);
            assert!(p.x > 3.0 && p.y.abs() < 0.02, "{thick} m thick, {high} high: at {p}, {:?}", a.was);
            assert_eq!(a.was.contains(&Medium::Climbing), high > 2.2, "{thick} m thick, {high} high: {:?}", a.was);
        }
    }
}

/// Rock that leans over it before one side, nearest to its head: gone by on the other.
#[test]
fn a_rock_before_its_head_is_gone_by() {
    let leans = |x: f64, y: f64, z: f64| y < 0.0 || (x > 2.0 + 4.0 * (1.61 - y).max(0.0) && z > -0.1 && y < 4.0);
    let mut a = Walk::new(leans, [1.0, 0.02, 0.0]);
    a.w.moves.hoist = Some(2.2);
    let p = a.go([1.0, 0.0], 2.5).run(4.0);
    assert!(p.x > 3.0, "at {p}, {:?}", a.was);
}

/// A wall before it that goes aside, too high for it: along it, to the side where it is farther, but not into a fall. One straight across holds it where it is.
#[test]
fn a_wall_that_goes_aside_is_gone_along() {
    for slant in [0.5, 1.0, -0.5, -1.0] {
        let wall = move |x: f64, y: f64, z: f64| y < 0.0 || x > 2.0 + slant * z;
        let mut a = Walk::new(wall, [1.0, 0.02, 0.0]);
        a.w.moves.hoist = Some(2.2);
        let p = a.go([1.0, 0.0], 2.5).run(4.0);
        assert!(p.z * f64::signum(slant) > 1.0 && p.y.abs() < 0.02, "{slant}: at {p}, {:?}", a.was);
        let drop = move |x: f64, y: f64, z: f64| wall(x, y, z) && (z * f64::signum(slant) < 0.6 || x > 2.0 + slant * z);
        let mut a = Walk::new(drop, [1.0, 0.02, 0.0]);
        a.w.moves.hoist = Some(2.2);
        let p = a.go([1.0, 0.0], 2.5).run(4.0);
        assert!(p.y.abs() < 0.02 && a.w.grounded, "{slant}, a fall beside it: at {p}, {:?}", a.was);
    }
    let mut a = Walk::new(block(5.0), [1.0, 0.02, 0.0]);
    a.w.moves.hoist = Some(2.2);
    let p = a.go([1.0, 0.0], 2.5).run(4.0);
    assert!(p.z.abs() < 1e-9 && p.x < 2.0, "at {p}");
}

/// A wall it takes hold of, and a roof over it at once: it lets go, once, until it stops asking for it.
#[test]
fn a_wall_without_a_way_up_is_let_go() {
    let roof = |x: f64, y: f64, _: f64| y < 0.0 || x > 2.0 || (y > 1.95 && y < 2.2 && x > 0.5);
    let mut a = Walk::new(roof, [1.0, 0.02, 0.0]);
    (a.w.moves.hoist, a.w.moves.climb) = (Some(2.2), Some(Climb { pace: 0.9, most: 2.3 }));
    let climbs = |a: &[Medium]| a.iter().filter(|m| **m == Medium::Climbing).count();
    a.go([1.0, 0.0], 2.5).run(8.0);
    assert!(climbs(&a.was) == 1 && a.w.grounded, "{:?}", a.was);
    a.go([0.0, 0.0], 0.0).run(0.1);
    a.go([1.0, 0.0], 2.5).run(0.6);
    assert_eq!(climbs(&a.was), 2, "{:?}", a.was);
}

#[test]
fn a_slope_too_steep_for_it_stays_so() {
    for degrees in [55.0f64, 62.0, 70.0] {
        let rise = degrees.to_radians().tan();
        let mut a = Walk::new(move |x: f64, y: f64, _: f64| y < 0.0 || y < (x - 2.0) * rise, [0.0, 0.02, 0.0]);
        a.w.moves.hoist = Some(2.2);
        a.go([1.0, 0.0], 2.5);
        let mut high = 0.0f64;
        for _ in 0..480 {
            a.step();
            high = high.max(a.w.position.y);
        }
        assert!(high < 0.6 && !a.was.contains(&Medium::Hoisting), "{degrees} degrees: {high} m up, {:?}", a.was);
    }
}

/// Nor does it go over it by jumping on its side, its top nearer from there. (At its foot it stands some 40 cm up, on the edge of its feet: told from there.)
#[test]
fn a_jump_on_a_slope_too_steep_for_it_takes_it_no_higher() {
    for degrees in [55f64, 65.0] {
        let run = 3.0 / degrees.to_radians().tan();
        let mut a = Walk::new(move |x, y, _| y < 0.0 || (x > 2.0 && y < 3.0 * ((x - 2.0) / run).min(1.0)), [0.0, 0.02, 0.0]);
        a.w.moves.hoist = Some(2.2);
        a.go([1.0, 0.0], 4.2);
        for k in 0..600 {
            a.w.input.jump = k % 2 == 0;
            a.step();
        }
        assert!(a.w.position.x < 2.0 + run, "{degrees} degrees: at {}, {:?}", a.w.position, a.was);
    }
}

#[test]
fn how_far_it_is_over_a_ledge_is_told() {
    let mut a = Walk::new(block(1.5), [1.6, 0.02, 0.0]);
    a.w.moves.hoist = Some(2.2);
    a.go([1.0, 0.0], 2.5);
    let mut last = 0.0;
    let mut steps = 0;
    for k in 0..240 {
        // (asked nothing once it has begun, it goes to the end of it)
        if a.w.moves.haul.is_some() {
            a.go([0.0, 0.0], 0.0);
        }
        a.step();
        if let Some(share) = a.w.moves.hoisting() {
            assert!(share >= last && share < 1.0 && a.w.moves.wall.is_some_and(|n| n[0] < -0.99), "step {k}: {share} after {last}");
            (last, steps) = (share, steps + 1);
        }
    }
    assert!(last > 0.95 && (40..150).contains(&steps), "{last} after {steps} steps");
    assert!((a.w.position.y - 1.5).abs() < 0.02 && a.w.moves.hoisting().is_none() && a.w.moves.wall.is_none());
}

#[test]
fn it_goes_over_no_ledge_where_it_has_no_room() {
    // (a slab 1.2 m over the ledge; then a ledge half a foot wide against the next wall)
    let slab = |x: f64, y: f64, z: f64| block(1.2)(x, y, z) || (x > 1.8 && y > 2.4 && y < 2.8);
    let narrow = |x: f64, y: f64, _: f64| y < 0.0 || (x > 2.0 && y < 1.2) || (x > 2.12 && y < 9.0);
    for k in 0..2 {
        let solid = move |x: f64, y: f64, z: f64| if k == 0 { slab(x, y, z) } else { narrow(x, y, z) };
        let mut a = Walk::new(solid, [0.0, 0.02, 0.0]);
        a.w.moves.hoist = Some(2.2);
        let p = a.go([1.0, 0.0], 2.5).run(3.0);
        assert!(p.y < 0.05 && !a.was.contains(&Medium::Hoisting), "case {k}: at {p}, {:?}", a.was);
    }
}

#[test]
fn it_climbs_a_wall_as_high_as_it_may() {
    let upright = block(10.0);
    let leaning = |x: f64, y: f64, _: f64| y < 0.0 || y < ((x - 2.0) * 70f64.to_radians().tan()).clamp(0.0, 10.0);
    let rough = |x: f64, y: f64, z: f64| y < 0.0 || (x > 2.0 + 0.08 * ((y * 5.0).sin() + (z * 7.0).cos()) && y < 10.0);
    let walls: [(&str, &dyn Fn(f64, f64, f64) -> bool); 3] = [("upright", &upright), ("leaning", &leaning), ("rough", &rough)];
    for (what, wall) in walls {
        let mut a = Walk::new(wall, [0.0, 0.02, 0.0]);
        a.w.moves.climb = Some(Climb { pace: 0.9, most: 6.0 });
        a.w.moves.hoist = Some(2.2);
        a.go([1.0, 0.0], 2.5).run(5.0);
        let p = a.w.position;
        assert!(a.w.moves.medium == Medium::Climbing && p.y > 2.0 && p.y < 4.5, "{what}, after 5 s: at {p}, {:?}", a.was);
        assert!((a.w.vy - 0.9).abs() < 0.2, "{what}: going up at {} m/s", a.w.vy);
        // (asked nothing: it holds)
        let held = a.go([0.0, 0.0], 0.0).run(2.0);
        assert!((held - p).length() < 0.08 && a.w.moves.medium == Medium::Climbing, "{what}: held at {held}, from {p}");
        // (no higher than it may)
        let top = a.go([1.0, 0.0], 2.5).run(8.0);
        assert!((top.y - 6.0).abs() < 0.05 && a.w.moves.medium == Medium::Climbing, "{what}: at {top}");
        // (along it, then down it)
        let along = a.go([0.0, 1.0], 2.5).run(1.0);
        assert!((along.z - top.z - 0.63).abs() < 0.2 && (along.y - top.y).abs() < 0.05, "{what}: along it, from {top} to {along}");
        a.w.moves.rise = -1.0;
        let down = a.go([0.0, 0.0], 0.0).run(8.0);
        assert!(down.y.abs() < 0.35 && a.w.grounded, "{what}: back down, at {down}, {:?}", a.was);
    }
    // (high enough for it to come to its top: over it)
    let mut a = Walk::new(block(5.0), [0.0, 0.02, 0.0]);
    a.w.moves.climb = Some(Climb { pace: 0.9, most: 6.0 });
    let p = a.go([1.0, 0.0], 2.5).run(9.0);
    assert!((p.y - 5.0).abs() < 0.02 && a.w.grounded && p.x > 2.5, "over the top: at {p}, {:?}", a.was);
    assert_eq!(a.was, [Medium::Air, Medium::Ground, Medium::Climbing, Medium::Hoisting, Medium::Ground], "each once");
}

#[test]
fn it_lets_go_of_a_wall() {
    for how in ["its climb taken", "asked away"] {
        let mut a = Walk::new(block(10.0), [0.0, 0.02, 0.0]);
        a.w.moves.climb = Some(Climb { pace: 0.9, most: 6.0 });
        let p = a.go([1.0, 0.0], 2.5).run(5.0);
        assert!(p.y > 2.0);
        if how == "asked away" {
            a.go([-1.0, 0.0], 2.5);
        } else {
            a.w.moves.climb = None;
        }
        a.step();
        assert!(a.w.moves.medium == Medium::Air && a.w.moves.wall.is_none(), "{how}: {:?}", a.was);
        let p = a.run(1.5);
        assert!(p.y < 0.05 && a.w.grounded, "{how}: at {p}, {:?}", a.was);
    }
}

#[test]
fn a_wall_it_goes_along_is_not_climbed() {
    let mut a = Walk::new(block(10.0), [1.6, 0.02, 0.0]);
    a.w.moves.climb = Some(Climb { pace: 0.9, most: 6.0 });
    a.w.moves.hoist = Some(2.2);
    let p = a.go([0.6, 0.8], 2.5).run(4.0);
    assert!(p.y < 0.05 && p.z > 6.0 && !a.was.contains(&Medium::Climbing), "at {p}, {:?}", a.was);
}

/// A beach down to a pool 4 m deep, the sea at 0, and a quay from x = 20 on, 0.5 m over it.
fn pool(x: f64, y: f64, _: f64) -> bool {
    y < (-0.25 * x).clamp(-4.0, 2.0) || (x > 20.0 && y < 0.5)
}

#[test]
fn it_swims_where_it_is_out_of_its_depth() {
    let mut a = Walk::new(pool, [0.0, 0.02, 0.0]);
    (a.w.moves.swim, a.w.moves.hoist, a.water) = (Some(SWIM), Some(2.2), Some((|_| 0.0) as Swell));
    let p = a.go([1.0, 0.0], 1.3).run(8.0);
    assert!(a.w.moves.medium == Medium::Swimming && (p.y + 1.25).abs() < 0.06, "at {p}, {:?}", a.was);
    assert_eq!(a.was, [Medium::Ground, Medium::Swimming], "once in the water, no going to and fro");
    // (no faster than it swims at most, whatever it is asked)
    let q = a.go([1.0, 0.0], 6.0).run(1.0);
    assert!((q.x - p.x - 2.0).abs() < 0.05, "{} m in a second", q.x - p.x);
    // Down, kept there, up again.
    a.w.moves.rise = -1.0;
    let down = a.go([0.0, 0.0], 0.0).run(1.5);
    assert!(a.w.moves.medium == Medium::Diving && down.y < -2.5, "at {down}, {:?}", a.was);
    a.w.moves.rise = 0.0;
    let from = a.run(1.0);
    let kept = a.run(3.0);
    assert!((kept - from).length() < 0.02, "kept at {kept}, from {from}");
    a.w.moves.rise = -1.0;
    let p = a.run(4.0);
    assert!((p.y + 0.25 * p.x).abs() < 0.06, "at the bottom: {p}");
    a.w.moves.rise = 1.0;
    a.run(5.0);
    a.w.moves.rise = 0.0;
    let up = a.run(1.0);
    assert!((up.y + 1.25).abs() < 0.06 && a.w.moves.medium == Medium::Swimming, "at {up}, {:?}", a.was);
    // Out of it by the quay, its edge 1.75 m over its feet.
    let p = a.go([1.0, 0.0], 1.3).run(14.0);
    assert!((p.y - 0.5).abs() < 0.02 && a.w.grounded && p.x > 20.2, "on the quay: at {p}, {:?}", a.was);
}

#[test]
fn it_walks_out_of_the_water_by_the_beach() {
    let mut a = Walk::new(pool, [10.0, -1.25, 0.0]);
    (a.w.moves.swim, a.water) = (Some(SWIM), Some((|_| 0.0) as Swell));
    let p = a.go([-1.0, 0.0], 1.3).run(9.0);
    assert!(a.w.grounded && p.x < 2.0 && a.was == [Medium::Swimming, Medium::Air, Medium::Ground] || a.was == [Medium::Swimming, Medium::Ground], "at {p}, {:?}", a.was);
}

#[test]
fn one_who_falls_in_comes_up() {
    let mut a = Walk::new(pool, [17.0, 6.0, 0.0]);
    (a.w.moves.swim, a.water) = (Some(SWIM), Some((|_| 0.0) as Swell));
    while a.w.moves.medium == Medium::Air || a.was.is_empty() {
        a.step();
    }
    assert!(a.was == [Medium::Air, Medium::Swimming] || a.was == [Medium::Air, Medium::Diving], "in the water without a landing: {:?}", a.was);
    let p = a.run(0.6);
    assert!(a.w.moves.medium == Medium::Diving && p.y < -1.9, "carried under: {p}");
    let p = a.run(4.0);
    assert!(a.w.moves.medium == Medium::Swimming && (p.y + 1.25).abs() < 0.06, "at {p}, {:?}", a.was);
}

#[test]
fn it_floats_as_the_swell_goes() {
    let mut a = Walk::new(pool, [17.0, -1.25, 0.0]);
    (a.w.moves.swim, a.water) = (Some(SWIM), Some((|t: f64| 0.3 * (t * 1.2).sin()) as Swell));
    a.run(2.0);
    for _ in 0..600 {
        a.step();
        let off = a.w.position.y + 1.25 - 0.3 * (a.time * 1.2).sin();
        assert!(off.abs() < 0.16 && a.w.moves.medium == Medium::Swimming, "{off} m from where it floats, {:?}", a.was);
    }
}

#[test]
fn it_goes_on_swimming_in_the_trough_of_a_steep_wave() {
    let mut a = Walk::new(pool, [17.0, -1.25, 0.0]);
    (a.w.moves.swim, a.water) = (Some(SWIM), Some((|t: f64| 0.6 * (t * 2.4).sin()) as Swell));
    a.run(12.0);
    assert!(!a.was.contains(&Medium::Air) && !a.was.contains(&Medium::Ground), "{:?}", a.was);
}

#[test]
fn it_sinks_if_it_is_made_to_and_drops_where_the_water_goes() {
    let mut a = Walk::new(pool, [17.0, -1.25, 0.0]);
    (a.w.moves.swim, a.water) = (Some(SWIM), Some((|_| 0.0) as Swell));
    a.w.moves.rise = -0.4;
    let p = a.run(3.0);
    assert!(p.y < -2.2 && p.y > -2.8, "{p}");
    a.water = None;
    let p = a.run(2.0);
    assert!((p.y + 4.0).abs() < 0.02 && a.w.grounded && a.w.moves.medium == Medium::Ground, "at {p}, {:?}", a.was);
}
