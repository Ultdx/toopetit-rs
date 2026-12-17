//! What a walker does off the ground it walks on, where its game lets it (`WalkerState::moves`): hauling itself up a ledge, climbing a wall too
//! steep to walk up, swimming. Part of [`walk_step`]: the same on a server and where a client foresees its own character.
//!
//! **No key climbs.** A walker asked to go against a wall, and held by it for [`PRESSED`] steps, looks at it: a place to stand on top, no higher
//! than `hoist` over the ground it left, and it hauls itself there; else it takes hold of it (`climb`), goes up as long as it is asked to go on, and holds on
//! where it is when it is asked nothing. Asked away from the wall, or its `climb` taken from it, it lets go. Only what is fixed in the world bears it.
//!
//! **In water** (`water`: its surface over the walker, told before each step) deeper than `swim.depth` over its feet, it swims: it floats, its
//! head out, as the surface goes; `rise` takes it under and up again, and left alone there it keeps its depth, but for one who fell in, which
//! comes up. It stands again where the bottom holds it, in a hand's depth less than where it began to swim: no going to and fro at the limit, nor
//! in the trough of a wave.
//!
//! A walker whose game gave it none of these is not looked at: its steps are the ones it had.

use glam::DVec3;

use crate::crossing::{self, Cross, TRAVERSES, Traverse};
use crate::walker::{WITHIN, WalkerQueries, WalkerState, advance};

/// Where a walker is, and what holds it there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Medium {
    #[default]
    Ground,
    Air,
    /// Holding on to a wall, going up it or not.
    Climbing,
    /// Going over a ledge, whatever it is asked meanwhile.
    Hoisting,
    /// In water, its head out or just under.
    Swimming,
    /// Its head under water.
    Diving,
    /// Going over something without stopping, whatever it is asked meanwhile (`crossing`).
    Crossing,
}

/// How it climbs a wall: how fast (m/s), and how high at most over the ground or the water it last left (m).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Climb {
    pub pace: f64,
    pub most: f64,
}

/// How it swims: the water over its feet that floats it (m), how fast at the surface, under it and at most (m/s).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Swim {
    pub depth: f64,
    pub surface: f64,
    pub under: f64,
    pub sprint: f64,
}

/// A walker on its way over a ledge: straight up, then onto it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Haul {
    pub from: DVec3,
    pub to: DVec3,
    /// How long it has been at it, and how long it takes (s); the part of it spent going up.
    time: f64,
    long: f64,
    up: f64,
}

impl Haul {
    /// How far it is, 0 to 1.
    pub fn share(&self) -> f64 {
        (self.time / self.long).clamp(0.0, 1.0)
    }
}

/// What a walker may do off the ground, what it is told of, and what it is doing.
#[derive(Debug, Clone, Default)]
pub struct Moves {
    /// The highest ledge it hauls itself onto (m over the ground or the water it last left: a jump takes it no higher).
    pub hoist: Option<f64>,
    pub climb: Option<Climb>,
    pub swim: Option<Swim>,
    /// What it goes over without stopping, the first that fits taken (`crossing`), and what it is going over.
    pub traverse: [Option<Traverse>; TRAVERSES],
    pub cross: Option<Cross>,
    /// The steps it has been on its feet since the last.
    pub(crate) rested: u32,
    /// Told before each step: how high the water's surface is over it (world m; none there), and which way it is asked to go up or down, in
    /// water and on a wall (-1 to 1).
    pub water: Option<f64>,
    pub rise: f64,
    pub medium: Medium,
    /// The wall it climbs or goes over: the way out of it (a unit vector).
    pub wall: Option<[f64; 2]>,
    pub haul: Option<Haul>,
    /// How high the ground or the water was that it last left.
    pub(crate) left: f64,
    /// The steps it has been held by a wall it is asked to go against, and where it was some of them ago.
    pub(crate) pressed: u32,
    since: DVec3,
    /// Whether a slope too steep for it held it meanwhile.
    sloped: bool,
    /// Beside a corner that holds a shoulder of it alone: the way it goes by it, and the steps left to.
    slip: ([f64; 2], u32),
    /// The steps it has hung on a wall without a way up, and where it last let go of such a one.
    hangs: u32,
    refused: Option<DVec3>,
    /// Whether it went under water because it was asked to.
    dives: bool,
}

/// The steps a walker is held by a wall before it looks for a way up.
const PRESSED: u32 = 8;
/// The steps between two looks at the same wall, and between two for a ledge over the one it climbs.
const AGAIN: u32 = 4;
/// The steps a corner holds it by a shoulder before it goes by it, and how fast it does, for how many steps at most.
const CORNER: u32 = 3;
const SLIPS: f64 = 1.5;
const SLIP_STEPS: u32 = 12;
/// The steps between two looks for a way over or along what it cannot stand on, and those it is held before it makes do with a narrower foothold.
const OTHERWISE: u32 = 16;
const NARROW: u32 = 24;
/// How far under its feet the ground may be behind a rim it goes over, and beside it where it goes along a wall (m).
const BEHIND: f64 = 0.6;
const BESIDE: f64 = 1.0;
/// The steps it hangs on a wall without a way up before it lets go, not `LEAST` m over the ground it left. It takes hold of none again so near, as long
/// as it goes on.
const HANGS: u32 = 45;
const LEAST: f64 = 0.5;
/// The share of what it is asked that it still goes, for a wall to hold it.
const HELD: f64 = 0.35;
/// The fastest it falls and still takes hold of a wall (m/s).
const CATCHES: f64 = 5.0;
/// Where its chest is, a share of its height: what it holds on to a wall with.
const CHEST: f64 = 0.62;
/// How fast it goes up to a ledge, then onto it (m/s).
const HAUL_UP: f64 = 1.5;
const HAUL_ON: f64 = 1.3;
/// How far its middle keeps from a wall it climbs beyond its own radius (m), how fast it comes to it, and how far from it a wall is lost.
const OFF_WALL: f64 = 0.03;
const TO_WALL: f64 = 0.03;
const LOST: f64 = 0.45;
/// How much less water than where it began to swim puts it back on its feet (m).
const STANDS: f64 = 0.15;
/// How near under its feet the bottom is, for it to stand there (m), and the share of the water that floats it under which it swims no more at all.
const BOTTOM: f64 = 0.15;
const SHALLOW: f64 = 0.4;
/// How fast water takes it to the pace it is asked (a share a second), and how fast one that fell in comes up (a share of its pace under).
const DRAG: f64 = 6.0;
const COMES_UP: f64 = 0.7;

impl Moves {
    /// Whether its game lets it do any of these.
    fn any(&self) -> bool {
        self.hoist.is_some() || self.climb.is_some() || self.swim.is_some() || self.traverse.iter().any(Option::is_some)
    }

    /// The highest ledge it goes over, over its feet, `climbing` or where it may climb: at least what its chest is over, or it would hang under the
    /// top of what it climbed for good. Off a wall, `risen` over the ground it left, it is the less high.
    fn over(&self, height: f64, climbing: bool, risen: f64) -> f64 {
        let (least, risen) = (if climbing || self.hoist.is_none() { CHEST * height + 0.2 } else { 0.0 }, if climbing { 0.0 } else { risen });
        (self.hoist.unwrap_or(0.0) - risen).max(least)
    }

    /// How far it is over the ledge it goes over, 0 to 1 (none: it goes over none).
    pub fn hoisting(&self) -> Option<f64> {
        self.haul.as_ref().map(Haul::share)
    }
}

pub(crate) fn way([x, z]: [f64; 2]) -> DVec3 {
    DVec3::new(x, 0.0, z)
}

/// The heights its body is looked for a wall before: from that it is stopped at, over its step, to that of its head (`walker.rs`).
fn body(w: &WalkerState) -> [f64; 5] {
    [w.step_height + 0.02, 0.4 * w.height, CHEST * w.height, 0.85 * w.height, w.height - 0.08]
}

impl WalkerState {
    /// How far over the ground it left it is, where it is not on it, or on a slope too steep for it (m).
    fn risen(&self) -> f64 {
        if self.grounded && self.steep.is_none() { 0.0 } else { (self.position.y - self.moves.left).max(0.0) }
    }
}

/// The walker's own box and `around` about it on each side, `up` over its head.
/// (under its feet to what it steps down onto: where it climbs, to the ground it left, which is sought behind a rim)
fn look(w: &WalkerState, q: &mut impl WalkerQueries, around: f64, up: f64) {
    let m = DVec3::new(w.radius + around, 0.0, w.radius + around);
    q.over(w.position - m - DVec3::Y * (BESIDE + 0.05 + w.risen()), w.position + m + DVec3::Y * (w.height + up));
}

/// Its step when it is not on its feet: true when it was one of these.
pub(crate) fn step(w: &mut WalkerState, q: &mut impl WalkerQueries, dt: f64) -> bool {
    if !w.moves.any() && matches!(w.moves.medium, Medium::Ground | Medium::Air) {
        return false;
    }
    if w.moves.haul.is_some() {
        haul(w, dt);
        return true;
    }
    if w.moves.cross.is_some() || (w.moves.traverse[0].is_some() && crossing::begins(w, q)) {
        crossing::step(w, dt);
        return true;
    }
    if w.moves.medium == Medium::Climbing {
        if climb(w, q, dt) {
            return true;
        }
        let_go(w);
    }
    swims(w, q, dt)
}

fn let_go(w: &mut WalkerState) {
    (w.moves.medium, w.moves.wall, w.moves.pressed) = (Medium::Air, None, 0);
    w.grounded = false;
}

/// After a step on its feet or in the air, `from` where it was: where it is now, and whether a wall held it.
pub(crate) fn walked(w: &mut WalkerState, q: &mut impl WalkerQueries, from: DVec3, dt: f64) {
    (w.moves.medium, w.moves.wall) = (if w.grounded { Medium::Ground } else { Medium::Air }, None);
    if w.grounded && w.steep.is_none() {
        w.moves.left = w.position.y;
    }
    held_by_a_wall(w, q, from, dt);
}

/// Asked to go against a wall that holds it for long enough: onto its top, or up it.
fn held_by_a_wall(w: &mut WalkerState, q: &mut impl WalkerQueries, from: DVec3, dt: f64) {
    if w.moves.hoist.is_none() && w.moves.climb.is_none() {
        return;
    }
    let [x, z] = w.input.move_xz;
    let l = (x * x + z * z).sqrt();
    if l * w.input.speed < 0.2 || w.vy < -CATCHES {
        (w.moves.pressed, w.moves.refused) = (0, None);
        return;
    }
    let to = [x / l, z / l];
    // (by what it went over some steps: on the side of a bump too steep for it, it goes a step on and is put back by the next, without end)
    let n = w.moves.pressed % PRESSED + 1;
    if n == 1 {
        (w.moves.since, w.moves.sloped) = (from, w.moves.sloped && w.moves.pressed > 0);
    }
    w.moves.sloped |= w.steep.is_some();
    if n > 1 && (w.position - w.moves.since).dot(way(to)) > HELD * l.min(1.0) * w.input.speed * dt * n as f64 {
        w.moves.pressed = 0;
        return;
    }
    w.moves.pressed += 1;
    if w.moves.pressed == CORNER {
        w.moves.slip = corner(w, q, to).map_or(([0.0; 2], 0), |away| (away, SLIP_STEPS));
    }
    if w.moves.slip.1 > 0 {
        w.moves.slip.1 -= 1;
        let (was, dir) = (w.position, w.moves.slip.0);
        advance(w, q, dir.map(|v| v * SLIPS * dt), false, w.radius);
        // (hardly any of it: straight beside it, where what is before it leaves no way but that one)
        if (w.position - was).length() < 0.3 * SLIPS * dt {
            let aside = dir[1] * to[0] - dir[0] * to[1];
            advance(w, q, [-to[1], to[0]].map(|v| v * aside.signum() * SLIPS * dt), false, w.radius);
        }
        if w.position != was {
            return;
        }
        w.moves.slip.1 = 0;
    }
    // (then again every few steps: some hundred rays where there is nothing to hold)
    if w.moves.pressed < PRESSED || (w.moves.pressed - PRESSED) % AGAIN != 0 {
        return;
    }
    let most = w.moves.over(w.height, false, w.risen());
    look(w, q, 1.4, most + w.height + 0.3);
    // (no wall over its step: the side of a bump, where a slope held it. Its feet are on it, what is left of it may be a centimetre)
    let bump = Face { to, near: 0.0, holds: false, low: true, aside: 0.0 };
    let Some(face) = facing(w, q, to, LOST).or_else(|| shoulder(w, q, to)).or(w.moves.sloped.then_some(bump)) else { return };
    if go_over(w, q, &face, most) {
        return;
    }
    // (no place to stand on it: over it if it is a rim, else up it, else along it if it goes aside)
    let otherwise = (w.moves.pressed - PRESSED) % OTHERWISE == 0 && w.moves.hoist.is_some();
    if otherwise && go_beyond(w, q, &face, most) {
        return;
    }
    if let Some(c) = w.moves.climb.filter(|_| face.holds && w.moves.refused.is_none_or(|p| (w.position - p).length() > LEAST)) {
        if w.position.y - w.moves.left < c.most {
            (w.moves.medium, w.moves.wall) = (Medium::Climbing, Some([-face.to[0], -face.to[1]]));
            (w.vy, w.grounded, w.steep, w.beside) = (0.0, false, None, None);
            return;
        }
    }
    if let Some(along) = otherwise.then(|| along(w, q, to)).flatten() {
        // (until the next look)
        w.moves.slip = (along, OTHERWISE - 1);
    }
}

/// Begins to haul itself over a rim, if that wall is one.
fn go_beyond(w: &mut WalkerState, q: &mut impl WalkerQueries, face: &Face, most: f64) -> bool {
    let Some(over) = beyond_a_rim(w, q, face, most) else { return false };
    begin_haul(w, over, face.to);
    true
}

/// Over a rim too thin to stand on, with ground behind it: where it is let go, over that ground at the rim's height.
fn beyond_a_rim(w: &WalkerState, q: &mut impl WalkerQueries, face: &Face, most: f64) -> Option<DVec3> {
    let (into, side) = (way(face.to), way([-face.to[1], face.to[0]]));
    let (mut rim, mut last) = (f64::NEG_INFINITY, None);
    // (from the ground it left, where it climbs)
    let under = BEHIND + w.risen();
    // (cell by cell first: a wall may be no thicker than one)
    for on in (0..6).map(|k| 0.005 + 0.01 * k as f64).chain((2..=24).map(|k| 0.05 * k as f64)) {
        let o = w.position + into * (face.near.max(0.0) + on) + side * face.aside + DVec3::Y * (most + 0.02);
        let mut top = |s: f64| q.ray(o + side * (s * w.radius), DVec3::NEG_Y, most + 0.02 + under, true).filter(|&t| t > WITHIN).map(|t| most + 0.02 - t);
        let tops = [-0.7, 0.0, 0.7].map(&mut top);
        if tops.iter().flatten().any(|&t| t > most) {
            return None;
        }
        rim = tops.iter().flatten().fold(rim, |m, &t| m.max(t));
        // (behind it: lower than what it would stand on, its feet flat)
        let Some(behind) = tops[1].filter(|&t| rim > t + 0.1 && t < 0.9 * w.step_height) else { continue };
        if standing(w, q, DVec3::new(o.x, w.position.y + behind, o.z), face.to, w.radius).is_some() {
            last = Some(o);
            break;
        }
    }
    let (o, up) = (last?, rim.max(0.0) + 0.04);
    let way_on = DVec3::new(o.x - w.position.x, 0.0, o.z - w.position.z);
    let l = way_on.length();
    let head = w.position + DVec3::Y * (w.height - 0.1);
    let clear = q.ray(head, DVec3::Y, up + 0.1, true).is_none()
        && [0.08, 0.5 * w.height, w.height - 0.1].into_iter().all(|h| {
            // (as wide as it is)
            [-0.75, 0.0, 0.75].into_iter().all(|s| q.ray(w.position + side * (s * w.radius) + DVec3::Y * (up + h), way_on / l, l + w.radius, true).is_none())
        });
    clear.then(|| DVec3::new(o.x, w.position.y + up, o.z))
}

/// The way along a wall that goes aside before it: to the side where it is farther, where there is ground; straight to that side every other time it is
/// looked for, as what is uneven before it may hold one that goes on at the same time.
fn along(w: &WalkerState, q: &mut impl WalkerQueries, to: [f64; 2]) -> Option<[f64; 2]> {
    const FAR: f64 = 0.8;
    let (mut farther, mut n) = (0.0, 0);
    for h in body(w) {
        let [a, b] = [-0.75, 0.75].map(|s| q.ray(w.position + way([-to[1], to[0]]) * (s * w.radius) + DVec3::Y * h, way(to), w.radius + FAR, true));
        if a.is_some() || b.is_some() {
            farther += b.unwrap_or(w.radius + FAR) - a.unwrap_or(w.radius + FAR);
            n += 1;
        }
    }
    // (how much farther for a metre beside it: 0.35, some 20 degrees)
    let goes = farther / (n as f64 * 1.5 * w.radius);
    if n == 0 || goes.abs() < 0.35 {
        return None;
    }
    let (s, ahead) = (goes.signum(), goes.abs().min(3.0));
    let l = (1.0 + ahead * ahead).sqrt();
    let dir = if (w.moves.pressed - PRESSED) / OTHERWISE % 2 == 1 { [-to[1] * s, to[0] * s] } else { [(-to[1] * s + to[0] * ahead) / l, (to[0] * s + to[1] * ahead) / l] };
    let aside = w.position + way([-to[1], to[0]]) * (s * 1.5 * w.radius) + DVec3::Y * w.step_height;
    q.ray(aside, DVec3::NEG_Y, w.step_height + BESIDE, true).map(|_| dir)
}

/// A wall before a walker.
struct Face {
    /// The way into it (a unit vector), and how far it is from the walker's middle, where it is nearest.
    to: [f64; 2],
    near: f64,
    /// Whether there is enough of it at its chest to hold on to.
    holds: bool,
    /// Whether it is no higher than a step: the side of a bump too steep for its feet.
    low: bool,
    /// How far beside its middle it is met (a corner before a shoulder; m, to the side `to` turned by a quarter).
    aside: f64,
}

/// What stands before its two shoulders, as far as its body reaches and some, at the heights it is stopped at: nothing where its middle meets something too.
fn shoulders(w: &WalkerState, q: &mut impl WalkerQueries, to: [f64; 2]) -> Option<[Option<f64>; 2]> {
    let mut near = [None::<f64>; 2];
    for h in body(w) {
        let mut ray = |s: f64| q.ray(w.position + way([-to[1], to[0]]) * (s * w.radius) + DVec3::Y * h, way(to), w.radius + 0.1, true);
        if ray(0.0).is_some() {
            return None;
        }
        for (near, s) in near.iter_mut().zip([-0.75, 0.75]) {
            *near = match (*near, ray(s)) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
        }
    }
    Some(near)
}

/// The way by a corner that holds one shoulder of it alone, its other side free: none over an edge.
fn corner(w: &WalkerState, q: &mut impl WalkerQueries, to: [f64; 2]) -> Option<[f64; 2]> {
    look(w, q, 0.8, w.height);
    let away = match shoulders(w, q, to)? {
        [Some(_), None] => [-to[1], to[0]],
        [None, Some(_)] => [to[1], -to[0]],
        _ => return None,
    };
    let there = w.position + way(away) * (2.0 * w.radius) + DVec3::Y * w.step_height;
    q.ray(there, DVec3::NEG_Y, 2.0 * w.step_height + 0.1, true).map(|_| away)
}

/// A corner it could not go by, as a wall met beside its middle: to be hauled onto.
fn shoulder(w: &WalkerState, q: &mut impl WalkerQueries, to: [f64; 2]) -> Option<Face> {
    let [left, right] = shoulders(w, q, to)?;
    let (near, aside) = match (left, right) {
        (Some(a), Some(b)) if b < a => (b, 0.75),
        (Some(a), _) => (a, -0.75),
        (None, b) => (b?, 0.75),
    };
    Some(Face { to, near, holds: false, low: false, aside: aside * w.radius })
}

/// The wall it finds toward `to`, no farther than `far` beyond its own radius.
fn facing(w: &WalkerState, q: &mut impl WalkerQueries, to: [f64; 2], far: f64) -> Option<Face> {
    let (r, reach) = (w.radius, w.radius + far);
    let side = [-to[1], to[0]];
    let (mut near, mut turn, mut turned) = (f64::INFINITY, 0.0, 0.0);
    let mut holds = false;
    let chest = CHEST * w.height;
    // (from the height its body is stopped at, `walker.rs`: what is lower it steps over; sought from higher, a step between the two had no face)
    for h in body(w) {
        let hits = [-0.75 * r, 0.0, 0.75 * r].map(|s| {
            let o = w.position + way(side) * s + DVec3::Y * h;
            q.ray(o, way(to), reach, true)
        });
        // (its middle's alone tells how far: a corner beside it does not hold it)
        near = hits[1].map_or(near, |t| near.min(t));
        if let [Some(a), _, Some(b)] = hits {
            turn += ((b - a) / (1.5 * r)).clamp(-2.0, 2.0);
            turned += 1.0;
        }
        holds |= h == chest && hits.iter().flatten().count() >= 2;
    }
    if !near.is_finite() {
        return None;
    }
    // (the wall's own line goes `turn` farther for each metre beside it)
    let k = if turned > 0.0 { turn / turned } else { 0.0 };
    let into = [to[0] - side[0] * k, to[1] - side[1] * k];
    let l = (into[0] * into[0] + into[1] * into[1]).sqrt();
    let into = [into[0] / l, into[1] / l];
    Some(Face { to: into, near: near * (into[0] * to[0] + into[1] * to[1]), holds, low: false, aside: 0.0 })
}

/// Begins to haul itself onto the top of that wall, if there is a place to stand there at most `most` over its feet.
fn go_over(w: &mut WalkerState, q: &mut impl WalkerQueries, face: &Face, most: f64) -> bool {
    let Some(to) = ledge(w, q, face, most) else { return false };
    begin_haul(w, to, face.to);
    true
}

/// Up to the height of `to`, then onto it.
fn begin_haul(w: &mut WalkerState, to: DVec3, into: [f64; 2]) {
    let (rise, on) = (to.y - w.position.y, way([to.x - w.position.x, to.z - w.position.z]).length());
    let (up, along) = (rise / HAUL_UP, on / HAUL_ON);
    w.moves.haul = Some(Haul { from: w.position, to, time: 0.0, long: up + along, up: up / (up + along) });
    (w.moves.medium, w.moves.wall) = (Medium::Hoisting, Some([-into[0], -into[1]]));
    (w.vy, w.grounded, w.steep, w.beside) = (0.0, false, None, None);
}

/// The place to stand nearest the edge of that wall's top.
fn ledge(w: &WalkerState, q: &mut impl WalkerQueries, face: &Face, most: f64) -> Option<DVec3> {
    // (what is lower it steps onto, on its feet; but where a slope holds them)
    let least = if face.low { 0.005 } else if w.grounded { 0.9 * w.step_height } else { 0.15 };
    let into = way(face.to);
    let head = w.position + DVec3::Y * (w.height - 0.1);
    let mut from = face.near.max(0.0) + 0.05;
    for _ in 0..9 {
        from += 0.09;
        let o = w.position + into * from + way([-face.to[1], face.to[0]]) * face.aside + DVec3::Y * (most + 0.02);
        let Some(t) = q.ray(o, DVec3::NEG_Y, most + 0.02 - least, true).filter(|&t| t > WITHIN) else { continue };
        // (held for long, a narrower one will do: on broken rock there may be no better)
        let foot = if w.moves.medium != Medium::Climbing && w.moves.pressed >= NARROW { 0.5 * w.radius } else { w.radius };
        let Some(to) = standing(w, q, DVec3::new(o.x, o.y - t, o.z), face.to, foot) else { continue };
        let rise = to.y - w.position.y;
        if rise < least || rise > most + 0.05 {
            continue;
        }
        // (room over it as it goes up, then from there onto the ledge)
        let back = into * (0.5 * w.radius);
        if [DVec3::ZERO, -back].into_iter().any(|b| q.ray(head + b, DVec3::Y, rise + 0.1, true).is_some()) {
            return None;
        }
        let way_on = DVec3::new(to.x - w.position.x, 0.0, to.z - w.position.z);
        let l = way_on.length();
        let open = [0.12, 0.5 * w.height, w.height - 0.1].into_iter().all(|h| q.ray(w.position + DVec3::Y * (rise + h), way_on / l, l, true).is_none());
        if open {
            return Some(to);
        }
    }
    None
}

/// Where its feet would be, standing about a place of the ground: none where it would not hold, or has no room. `to`: the way it comes.
/// `foot`: how wide it stands (its radius, or less).
pub(crate) fn standing(w: &WalkerState, q: &mut impl WalkerQueries, at: DVec3, to: [f64; 2], foot: f64) -> Option<DVec3> {
    let e = 0.6 * foot;
    let (ahead, side) = (way(to) * e, way([-to[1], to[0]]) * e);
    let over = w.step_height + 0.05;
    let mut ground = |p: DVec3| q.ray(p + DVec3::Y * over, DVec3::NEG_Y, 2.0 * over, true).map(|t| if t > WITHIN { p.y + over - t } else { f64::INFINITY });
    let h = [at, at + ahead, at - ahead, at + side, at - side].map(&mut ground);
    let middle = h[0]?;
    // (nothing of it within the rock; two of its four sides at least on what its middle stands on)
    if h.iter().flatten().any(|v| !v.is_finite() || v - middle > w.step_height) {
        return None;
    }
    let holds = |v: &Option<f64>| v.is_some_and(|v| (v - middle).abs() <= 0.6 * w.step_height);
    if h[1..].iter().filter(|v| holds(v)).count() < 2 || !(holds(&h[1]) || holds(&h[2])) {
        return None;
    }
    let slope = |a: Option<f64>, b: Option<f64>| match (a, b) {
        (Some(a), Some(b)) => (a - b).abs() / (2.0 * e),
        (Some(v), None) | (None, Some(v)) => (v - middle).abs() / e,
        _ => 0.0,
    };
    let steep = if w.max_slope.is_finite() { w.max_slope } else { 1.2 };
    if slope(h[1], h[2]) > steep || slope(h[3], h[4]) > steep {
        return None;
    }
    let feet = h.iter().flatten().filter(|v| holds(&Some(**v))).fold(middle, |m, &v| m.max(v));
    let feet = DVec3::new(at.x, feet, at.z);
    let room = [DVec3::ZERO, ahead, -ahead, side, -side].into_iter().all(|d| q.ray(feet + d + DVec3::Y * (w.step_height + 0.05), DVec3::Y, w.height - w.step_height - 0.1, true).is_none());
    room.then_some(feet)
}

/// A step of its way over a ledge.
fn haul(w: &mut WalkerState, dt: f64) {
    let Some(h) = w.moves.haul.as_mut() else { return };
    h.time += dt;
    let h = *h;
    let smooth = |k: f64| k * k * (3.0 - 2.0 * k);
    let at = |share: f64| {
        if share < h.up {
            DVec3::new(h.from.x, h.from.y + (h.to.y - h.from.y) * smooth(share / h.up), h.from.z)
        } else {
            let k = smooth((share - h.up) / (1.0 - h.up));
            DVec3::new(h.from.x + (h.to.x - h.from.x) * k, h.to.y, h.from.z + (h.to.z - h.from.z) * k)
        }
    };
    // (moved by what it goes in this step, not put there: a client's own character, corrected meanwhile, keeps its correction)
    let share = h.share();
    let by = at(share) - at(((h.time - dt) / h.long).clamp(0.0, 1.0));
    w.position += by;
    w.vy = by.y / dt;
    if share >= 1.0 {
        (w.vy, w.grounded) = (0.0, true);
        (w.moves.haul, w.moves.medium, w.moves.wall, w.moves.pressed, w.moves.left) = (None, Medium::Ground, None, 0, h.to.y);
    }
}

/// A step on the wall it holds on to: false when it holds it no more.
fn climb(w: &mut WalkerState, q: &mut impl WalkerQueries, dt: f64) -> bool {
    let (Some(c), Some(out)) = (w.moves.climb, w.moves.wall) else { return false };
    let most = w.moves.over(w.height, true, 0.0);
    look(w, q, 1.4, most + w.height + 0.3);
    let Some(face) = facing(w, q, [-out[0], -out[1]], LOST) else { return false };
    let into = way(face.to);
    let side = DVec3::new(-face.to[1], 0.0, face.to[0]);
    let asked = way(w.input.move_xz) * if w.input.speed > 0.0 { 1.0 } else { 0.0 };
    let (toward, aside) = (asked.dot(into).clamp(-1.0, 1.0), asked.dot(side).clamp(-1.0, 1.0));
    if toward < -0.5 {
        return false;
    }
    let up = if w.moves.rise != 0.0 { w.moves.rise.clamp(-1.0, 1.0) } else if toward > 0.3 { toward } else { 0.0 };
    w.moves.pressed = w.moves.pressed.wrapping_add(1);
    if up > 0.0 && w.moves.pressed % AGAIN == 0 && go_over(w, q, &face, most) {
        return true;
    }
    if up > 0.0 && w.moves.pressed % OTHERWISE == 0 && w.moves.hoist.is_some() && go_beyond(w, q, &face, most) {
        return true;
    }
    // (its chest over the top of what it climbs, and no place to stand there: no farther)
    let mut dy = if up > 0.0 && !face.holds { 0.0 } else { up * c.pace * dt };
    if dy > 0.0 {
        dy = dy.min((w.moves.left + c.most - w.position.y).max(0.0));
        if q.ray(w.position + DVec3::Y * (w.height - 0.1), DVec3::Y, dy + 0.1, true).is_some() {
            dy = 0.0;
        }
    }
    if dy < 0.0 {
        if let Some(t) = q.ray(w.position + DVec3::Y * 0.3, DVec3::NEG_Y, 0.32 - dy, true) {
            w.position.y += 0.3 - t;
            (w.vy, w.grounded, w.moves.medium, w.moves.wall, w.moves.pressed) = (0.0, true, Medium::Ground, None, 0);
            return true;
        }
    }
    // (it hardly left the ground, and asks for a way up there is not: on its feet again, for another way)
    w.moves.hangs = if up > 0.0 && dy == 0.0 && w.position.y - w.moves.left < LEAST { w.moves.hangs + 1 } else { 0 };
    if w.moves.hangs > HANGS {
        (w.moves.hangs, w.moves.refused) = (0, Some(w.position));
        return false;
    }
    let was = w.position;
    w.position.y += dy;
    // (as near the wall as it is wide, along it as it is asked)
    w.position += into * (face.near - w.radius - OFF_WALL).clamp(-TO_WALL, TO_WALL);
    let along = side * aside * 0.7 * c.pace * dt;
    if along != DVec3::ZERO {
        let l = along.length();
        let free = [w.step_height + 0.1, CHEST * w.height, w.height - 0.1].into_iter().all(|h| q.ray(was + DVec3::Y * h, along / l, w.radius + l, true).is_none());
        if free {
            w.position += along;
        }
    }
    (w.vy, w.grounded) = (dy / dt, false);
    w.moves.wall = Some([-face.to[0], -face.to[1]]);
    true
}

/// A step in water deep enough to float it: false when it is not.
fn swims(w: &mut WalkerState, q: &mut impl WalkerQueries, dt: f64) -> bool {
    let (Some(s), Some(surface)) = (w.moves.swim, w.moves.water) else { return false };
    let swam = matches!(w.moves.medium, Medium::Swimming | Medium::Diving);
    let depth = surface - w.position.y;
    if !swam && depth < s.depth {
        return false;
    }
    // (in less, on its feet again if it finds the bottom: between two waves, it only goes down with the water)
    if depth < s.depth - STANDS {
        look(w, q, 0.1, 0.3);
        let bottom = q.ray(w.position + DVec3::Y * 0.3, DVec3::NEG_Y, 0.3 + BOTTOM, true).is_some();
        if bottom || depth < SHALLOW * s.depth {
            return false;
        }
    }
    let from = w.position;
    let relief_only = q.area(w, dt);
    (w.grounded, w.steep, w.beside) = (false, None, None);
    let under = depth - w.height > if w.moves.medium == Medium::Diving { 0.05 } else { 0.25 };
    let rise = w.moves.rise.clamp(-1.0, 1.0);
    w.moves.dives = (w.moves.dives && under) || rise < 0.0;
    // Along: as it walks, no faster than it swims.
    let pace = w.input.speed.min(s.sprint);
    let motion = w.input.move_xz.map(|m| m * pace * dt);
    advance(w, q, motion, relief_only, w.radius);
    // Up and down: where it is asked; else its depth kept under water, its head out at the surface.
    let float = surface - s.depth;
    let want = if rise < 0.0 || (rise > 0.0 && w.position.y < float - 0.2) {
        rise * s.under
    } else if under {
        if w.moves.dives { 0.0 } else { COMES_UP * s.under }
    } else {
        (4.0 * (float - w.position.y)).clamp(-1.0, 1.0)
    };
    w.vy += (want - w.vy) * (DRAG * dt).min(1.0);
    let dy = w.vy * dt;
    if dy > 0.0 && q.ray(w.position + DVec3::Y * (w.height - 0.05), DVec3::Y, dy + 0.05, true).is_some() {
        w.vy = 0.0;
    } else {
        w.position.y += dy;
    }
    // (the bottom under it: what its feet meet)
    let (top, e) = (w.step_height + 0.02, 0.7 * w.radius);
    let over = w.position + DVec3::Y * top;
    let feet = [[0.0, 0.0], [e, 0.0], [-e, 0.0], [0.0, e], [0.0, -e]];
    let ground = feet.into_iter().filter_map(|f| q.ray(over + way(f), DVec3::NEG_Y, top, true)).filter(|&t| t > WITHIN).fold(f64::INFINITY, f64::min);
    if ground.is_finite() {
        w.position.y = over.y - ground;
        w.vy = w.vy.max(0.0);
    }
    w.moves.medium = if under { Medium::Diving } else { Medium::Swimming };
    w.moves.wall = None;
    w.moves.left = float;
    if !under {
        held_by_a_wall(w, q, from, dt);
    }
    true
}
