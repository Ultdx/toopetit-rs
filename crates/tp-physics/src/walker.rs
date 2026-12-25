//! Raycast-driven walking character (`walker.ts` + `character.ts`).
//!
//! Uses fast axis-aligned ray casts against static voxels and dynamic bodies instead of
//! capsule shape-sweeps against 1 cm heightfields (~7 µs per ray vs 7–70 ms per sweep).
//! A kinematic capsule follows in Rapier so dynamic rigid bodies bump into and get pushed by
//! the walker.

use std::collections::VecDeque;

use glam::DVec3;
use rapier3d::prelude::{
    ColliderBuilder, ColliderHandle, ColliderSet, RigidBodyBuilder, RigidBodyHandle, RigidBodySet,
    Vector,
};

use crate::floating_origin::FloatingOrigin;
use crate::walker_moves::{self, Moves};

/// Player/NPC movement input for a walking step.
#[derive(Debug, Clone, Copy, Default)]
pub struct WalkerInput {
    pub move_xz: [f64; 2],
    pub speed: f64,
    pub jump: bool,
    pub seq: Option<u32>,
    pub step: Option<u64>,
}

/// Core pure walker state shared between local simulation and client prediction.
#[derive(Debug, Clone)]
pub struct WalkerState {
    pub radius: f64,
    pub height: f64,
    pub step_height: f64,
    pub jump_speed: f64,
    /// Feet position in world metres (`f64`).
    pub position: DVec3,
    pub vy: f64,
    pub grounded: bool,
    pub input: WalkerInput,
    /// The steepest ground it walks up (its slope, 1 for 45°): steeper, it slides down, and neither steps nor jumps up from it. Infinite:
    /// none is too steep (the oracle's walker climbs all that rises less than its step).
    pub max_slope: f64,
    /// The ground under it since its last step, when it is too steep: the way up (a unit vector).
    pub steep: Option<[f64; 2]>,
    /// In the air beside a wall that stands where its feet would be: the way to the wall (a unit vector).
    pub beside: Option<[f64; 2]>,
    /// Where it was when it last got anywhere, the steps it has been asked to move since, and whether it is caught there, in a nook of the
    /// rock no wider than itself: it then draws itself in (`TIGHT`) to leave.
    caught: (DVec3, u32, bool),
    /// What it may do off the ground (hauling itself up a ledge, climbing, swimming), and what it is doing.
    pub moves: Moves,
}

/// How fast it slides down a ground too steep (m/s).
const SLIDE: f64 = 2.5;
/// How fast it is held off a wall it falls along (m/s).
const ASIDE: f64 = 1.5;
/// How far aside it goes in a step at most, by a post before it (m).
const AROUND: f64 = 0.04;
/// How far under its feet the ground is read for its slope (m).
const DEEP: f64 = 1.0;
/// How far beyond a place it would step up to the ground is read, for what goes on rising (m).
const BEYOND: f64 = 0.12;
/// How far it goes when it gets anywhere, how many steps it tries to before it is taken for caught (m, steps).
const AWAY: f64 = 0.35;
const TRIES: u32 = 45;
/// The part of its radius a walker caught in a nook keeps.
const TIGHT: f64 = 0.3;
/// A ray that meets matter nearer than this started within it (m).
pub(crate) const WITHIN: f64 = 1e-6;

impl WalkerState {
    pub fn new(feet: DVec3, radius: f64, height: f64, step_height: f64, jump_height: f64) -> Self {
        Self {
            radius,
            height,
            step_height,
            jump_speed: (2.0 * 9.81 * jump_height.max(0.0)).sqrt(),
            position: feet,
            vy: 0.0,
            grounded: false,
            input: WalkerInput::default(),
            max_slope: f64::INFINITY,
            steep: None,
            beside: None,
            caught: (feet, 0, false),
            moves: Moves::default(),
        }
    }

    /// What it moves by in a step: what it is asked, without what climbs a ground too steep, sliding down it; off the wall it falls along.
    fn motion(&self, dt: f64) -> [f64; 2] {
        let mut d = self.input.move_xz.map(|m| m * self.input.speed * dt);
        let off = if self.grounded { self.steep.map(|up| (up, SLIDE)) } else { self.beside.map(|to| (to, ASIDE)) };
        if let Some((to, pace)) = off {
            let toward = (d[0] * to[0] + d[1] * to[1]).max(0.0) + pace * dt;
            (d[0], d[1]) = (d[0] - to[0] * toward, d[1] - to[1] * toward);
        }
        d
    }
}

/// World query callbacks required by [`walk_step`].
pub trait WalkerQueries {
    /// Prepare static/dynamic candidates in `walker_area(w, dt)`. Returns true if only generated
    /// heightfield relief exists in the area (allowing upper wall rays to skip static voxels).
    fn area(&mut self, w: &WalkerState, dt: f64) -> bool;
    /// The horizontal displacement allowed by dynamic obstacles before checking the static walls.
    fn displacement(&self, _w: &WalkerState, _axis: usize, d: f64) -> f64 { d }
    /// True when the box swept by wall rays along `axis` (`0` = X, `2` = Z) is definitely clear.
    fn sweep_clear(&mut self, w: &WalkerState, axis: usize, d: f64) -> bool;
    /// Cast a ray from `origin` along unit `dir` up to `length`. `include_statics = false` tests
    /// dynamic bodies only.
    fn ray(&mut self, origin: DVec3, dir: DVec3, length: f64, include_statics: bool) -> Option<f64>;
    /// The candidates between two corners of a box, for rays that go beyond the area of a step (`walker_moves`).
    fn over(&mut self, _lo: DVec3, _hi: DVec3) {}
    /// Called when the last ray hit a wall along `dir` (pushes dynamic bodies lightly).
    fn on_wall(&mut self, _dir: DVec3) {}
}

/// Axis-aligned bounding box covering all rays cast during one [`walk_step`].
#[inline]
pub fn walker_area(w: &WalkerState, dt: f64) -> (DVec3, DVec3) {
    let p = w.position;
    let d = w.motion(dt);
    let m = w.radius + d[0].abs().max(d[1].abs()).max(if w.caught.1 + 1 >= TRIES { AWAY } else { 0.0 }) + 0.1;
    let under = if w.max_slope.is_finite() { DEEP + 0.1 } else { 0.6 };
    let lo = DVec3::new(p.x - m, p.y - under - (-w.vy * dt).max(0.0), p.z - m);
    let hi = DVec3::new(p.x + m, p.y + w.height + 0.2 + (w.vy * dt).max(0.0), p.z + m);
    (lo, hi)
}

/// Box swept by the horizontal wall rays along `axis` (`0` = X, `2` = Z) for displacement `d`.
#[inline]
pub fn sweep_box(w: &WalkerState, axis: usize, d: f64) -> (DVec3, DVec3) {
    let p = w.position;
    let r = w.radius;
    let mut lo = DVec3::new(0.0, p.y + w.step_height + 0.02, 0.0);
    let mut hi = DVec3::new(0.0, p.y + w.height - 0.08, 0.0);
    let other = 2 - axis;
    let end = p[axis] + d.signum() * (r + d.abs());
    lo[axis] = p[axis].min(end);
    hi[axis] = p[axis].max(end);
    lo[other] = p[other] - 0.75 * r;
    hi[other] = p[other] + 0.75 * r;
    (lo, hi)
}

/// Execute one pure raycast walking step (walls, step-up, 3×3 ground rays, gravity, ceiling).
pub fn walk_step(w: &mut WalkerState, q: &mut impl WalkerQueries, dt: f64) {
    if walker_moves::step(w, q, dt) {
        return;
    }
    let start = w.position;
    on_its_feet(w, q, dt);
    walker_moves::walked(w, q, start, dt);
}

/// Its step on the ground and in the air.
fn on_its_feet(w: &mut WalkerState, q: &mut impl WalkerQueries, dt: f64) {
    let relief_only = q.area(w, dt);
    let motion = w.motion(dt);
    if w.input.jump && w.grounded && w.steep.is_none() {
        w.vy = w.jump_speed;
        w.grounded = false;
    }

    let bounded = w.max_slope.is_finite();
    if bounded {
        look_for_a_way(w, q);
    }
    let r = if w.caught.2 { TIGHT * w.radius } else { w.radius };
    let from = w.position;
    advance(w, q, motion, relief_only, r);

    // 3×3 ground rays from step height downward.
    w.vy = (w.vy - 9.81 * dt).max(-30.0);
    let fall = -w.vy * dt;
    let top = w.step_height + 0.02;
    let reach = top + fall.max(0.0) + if w.grounded { 0.12 } else { 0.01 };
    let mut ground = f64::NEG_INFINITY;
    let mut under = [f64::NEG_INFINITY; 9];
    for i in -1..=1 {
        for k in -1..=1 {
            let o = DVec3::new(
                w.position.x + (i as f64) * 0.7 * r,
                w.position.y + top,
                w.position.z + (k as f64) * 0.7 * r,
            );
            if let Some(hit) = q.ray(o, DVec3::NEG_Y, if bounded { reach.max(top + DEEP) } else { reach }, true) {
                let h = w.position.y + top - hit;
                if bounded {
                    under[((i + 1) + 3 * (k + 1)) as usize] = h;
                } else {
                    ground = ground.max(h);
                }
            }
        }
    }
    if bounded {
        ground = footing(w, q, &under, top, w.position.y + top - reach);
        // (up where its head has no room: the step not taken)
        let up = ground - w.position.y;
        if up > 1e-3 && (from.x, from.z) != (w.position.x, w.position.z) {
            let head = DVec3::new(w.position.x, w.position.y + w.height - 0.08, w.position.z);
            if q.ray(head, DVec3::Y, up, true).is_some_and(|t| t > WITHIN) {
                (w.position.x, w.position.z) = (from.x, from.z);
                ground = if w.grounded { w.position.y } else { f64::NEG_INFINITY };
            }
        }
        w.steep = too_steep(w, &under);
        w.beside = beside(w, &under);
    }

    if w.vy <= 0.0 && ground.is_finite() {
        w.position.y = ground;
        w.vy = 0.0;
        w.grounded = true;
    } else {
        if w.vy > 0.0 {
            let head = DVec3::new(w.position.x, w.position.y + w.height - 0.05, w.position.z);
            if q.ray(head, DVec3::Y, w.vy * dt + 0.05, true).is_some() {
                w.vy = 0.0;
            }
        }
        w.position.y += w.vy * dt;
        w.grounded = false;
    }
}

/// Its way along the ground in a step, axis by axis for smooth wall sliding; `r`: how wide it is.
pub(crate) fn advance(w: &mut WalkerState, q: &mut impl WalkerQueries, motion: [f64; 2], relief_only: bool, r: f64) {
    let bounded = w.max_slope.is_finite();
    for axis in [0usize, 2usize] {
        let d = q.displacement(w, axis, motion[axis >> 1]);
        if d == 0.0 {
            continue;
        }
        let dir = if axis == 0 {
            DVec3::new(d.signum(), 0.0, 0.0)
        } else {
            DVec3::new(0.0, 0.0, d.signum())
        };
        let side = if axis == 0 { DVec3::Z } else { DVec3::X };
        if q.sweep_clear(w, axis, d) {
            w.position[axis] += d;
            continue;
        }
        let mut free = true;
        let low_h = w.step_height + 0.02;
        for h in [low_h, 0.7, 1.15, w.height - 0.08] {
            let include_statics = !relief_only || (h - low_h).abs() < 1e-9;
            for s in [-0.75 * r, 0.0, 0.75 * r] {
                let origin = w.position + side * s + DVec3::new(0.0, h, 0.0);
                let hit = q.ray(origin, dir, r + d.abs(), include_statics);
                // (one that starts within the rock, where a fall along a wall left it, tells nothing of the way: held by it, the walker
                // was held from every side, for good)
                if hit.is_some_and(|t| !(bounded && t < WITHIN)) {
                    free = false;
                    q.on_wall(dir);
                    break;
                }
            }
            if !free {
                break;
            }
        }
        // (a post, between these rays or not: gone by on the side it goes to already, else on the nearer)
        if bounded && !relief_only {
            if let Some(s) = post(w, q, dir, side, r, r + d.abs()) {
                let other = motion[1 - (axis >> 1)];
                let aside = side * if other.abs() > 0.25 * d.abs() { other.signum() } else if s > 0.0 { -1.0 } else { 1.0 };
                let by = d.abs().min(AROUND);
                let clear = [low_h, 0.7, 1.15, w.height - 0.08].into_iter().all(|h| {
                    [-0.75 * r, 0.0, 0.75 * r].into_iter().all(|s| q.ray(w.position + dir * s + DVec3::Y * h, aside, r + by, true).is_none_or(|t| t < WITHIN))
                });
                if clear {
                    let across = 2 - axis;
                    w.position[across] += q.displacement(w, across, aside[across] * by);
                }
                continue;
            }
        }
        if free {
            w.position[axis] += d;
        }
    }
}

/// A post before it: what stands as high as its thigh at least, narrower than its body, not before both its shoulders. How far beside its middle (m, along
/// `side`). The three rays its width is told by, 16 cm apart, let a post between two of them through.
fn post(w: &WalkerState, q: &mut impl WalkerQueries, dir: DVec3, side: DVec3, r: f64, reach: f64) -> Option<f64> {
    let low = w.step_height + 0.02;
    let mut hit = |s: f64, h: f64| q.ray(w.position + side * (s * r) + DVec3::Y * h, dir, reach, true).is_some_and(|t| t >= WITHIN);
    let held = [-0.75, 0.75].map(|s| hit(s, 0.7));
    // (a wall, most often: told at once)
    if held == [true, true] {
        return None;
    }
    let (mut sum, mut n) = (0.0, 0);
    for s in [-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75] {
        if hit(s, 0.7) && hit(s, low) {
            (sum, n) = (sum + s * r, n + 1);
        }
    }
    // (before a shoulder: no farther than a post goes, or it is the corner of something wide)
    let wide = n == 0 || [(-0.75, -1.6), (0.75, 1.6)].into_iter().any(|(s, beyond)| hit(s, low) && (hit(beyond, 0.7) || hit(beyond, low)));
    (!wide).then(|| sum / n as f64)
}

/// Whether it is caught: asked to move and got nowhere for a while, its body held within `AWAY` on every side.
fn look_for_a_way(w: &mut WalkerState, q: &mut impl WalkerQueries) {
    let (spot, tries, _) = w.caught;
    if (w.position - spot).length() > AWAY {
        w.caught = (w.position, 0, false);
        return;
    }
    let [x, z] = w.input.move_xz;
    if (x * x + z * z).sqrt() * w.input.speed < 0.2 {
        return;
    }
    w.caught.1 = tries + 1;
    if w.caught.1 < TRIES || w.caught.1 % 15 != 0 {
        return;
    }
    let r = w.radius;
    w.caught.2 = [(DVec3::X, DVec3::Z), (DVec3::NEG_X, DVec3::Z), (DVec3::Z, DVec3::X), (DVec3::NEG_Z, DVec3::X)].into_iter().all(|(dir, side)| {
        [w.step_height + 0.02, 0.7, 1.15, w.height - 0.08].into_iter().any(|h| {
            [-0.75 * r, 0.0, 0.75 * r].into_iter().any(|s| q.ray(w.position + side * s + DVec3::Y * h, dir, r + AWAY, true).is_some())
        })
    });
}

/// The ground its 3 by 3 rays give it: the highest, without the places higher than its feet where the ground goes on rising too steeply
/// beyond them (a wall's foot, not a step: a step is flat past its edge); none lower than `least`. With nothing under its middle nor on
/// two sides of it, such a place does not hold it either way: it is the face of the wall it falls along, or the lip of a ledge beside it.
/// Buried by what fell on it or was put there, it stays at the height it is at.
fn footing(w: &WalkerState, q: &mut impl WalkerQueries, under: &[f64; 9], top: f64, least: f64) -> f64 {
    // (its middle within the matter, higher than a step: no wall it falls along goes that far into it. Its rays tell nothing of the ground, and it fell through it for good)
    if under[4] >= w.position.y + top - WITHIN {
        return w.position.y;
    }
    // (a ray that started within the rock tells a wall there, not a place to stand)
    let ground = |c: usize| under[c] >= least && under[c] < w.position.y + top - WITHIN;
    let mut order: Vec<usize> = (0..9).filter(|&c| ground(c)).collect();
    order.sort_by(|&a, &b| under[b].total_cmp(&under[a]));
    let reach = 0.7 * w.radius;
    let held = (0..=4).any(|c| ground(c) && ground(8 - c));
    // (a lip under the edge of its feet alone, deeper than a step under the rest: it slips off, unless it goes toward it)
    if !held && under[4] < w.position.y - w.step_height - 0.05 {
        let to = order.iter().fold([0.0, 0.0], |t, &c| [t[0] + (c % 3) as f64 - 1.0, t[1] + (c / 3) as f64 - 1.0]);
        let [x, z] = w.input.move_xz;
        if (x * to[0] + z * to[1]) * w.input.speed <= 0.25 * (to[0] * to[0] + to[1] * to[1]).sqrt() {
            return f64::NEG_INFINITY;
        }
    }
    for &c in &order {
        let h = under[c];
        if held && h <= w.position.y + 0.02 {
            return h;
        }
        let (i, k) = ((c % 3) as f64 - 1.0, (c / 3) as f64 - 1.0);
        // (outward from it; under its middle, the way it goes)
        let out = if c == 4 { w.input.move_xz } else { [i, k] };
        let l = (out[0] * out[0] + out[1] * out[1]).sqrt();
        if l < 1e-6 {
            return h;
        }
        let o = DVec3::new(
            w.position.x + i * reach + out[0] / l * BEYOND,
            w.position.y + top,
            w.position.z + k * reach + out[1] / l * BEYOND,
        );
        // (within the rock already: it rises over that)
        let beyond = q.ray(o, DVec3::NEG_Y, top + 0.1, true).map_or(f64::NEG_INFINITY, |t| if t < WITHIN && !held { f64::INFINITY } else { o.y - t });
        if beyond - h <= w.max_slope * BEYOND {
            return h;
        }
    }
    // (all of them on a wall's foot: the lowest, what it stands deepest on)
    order.last().filter(|_| held).map_or(f64::NEG_INFINITY, |&c| under[c])
}

/// Which way the wall is that stands within its footprint, over its feet: none when it is as much on every side, as in a cleft.
fn beside(w: &WalkerState, under: &[f64; 9]) -> Option<[f64; 2]> {
    let y = w.position.y;
    if under.iter().all(|&h| h <= y + 0.02) {
        return None;
    }
    let g = gradient(&under.map(|h| h.clamp(y - w.step_height, y + w.step_height)), 0.7 * w.radius);
    let l = (g[0] * g[0] + g[1] * g[1]).sqrt();
    (l > 1e-6).then(|| [g[0] / l, g[1] / l])
}

/// The slope of 3 by 3 heights `e` apart, from its sides' means.
fn gradient(h: &[f64; 9], e: f64) -> [f64; 2] {
    let side = |a: [usize; 3]| (h[a[0]] + h[a[1]] + h[a[2]]) / 3.0;
    [(side([2, 5, 8]) - side([0, 3, 6])) / (2.0 * e), (side([6, 7, 8]) - side([0, 1, 2])) / (2.0 * e)]
}

/// Whether the ground of its 3 by 3 rays is too steep to stand on: it rises on one side of its middle and falls on the other (a ledge by
/// a wall is flat on one, the lip of a cliff on the other). The way up.
fn too_steep(w: &WalkerState, under: &[f64; 9]) -> Option<[f64; 2]> {
    let h = under.map(|h| h.max(w.position.y - DEEP));
    let e = 0.7 * w.radius;
    let g = gradient(&h, e);
    let l = (g[0] * g[0] + g[1] * g[1]).sqrt();
    if l <= w.max_slope {
        return None;
    }
    let up = [g[0] / l, g[1] / l];
    // (the heights half a foot up and down that way, from the axes')
    let (dx, dz) = (if up[0] > 0.0 { 1i32 } else { -1 }, if up[1] > 0.0 { 1i32 } else { -1 });
    let at = |s: i32| {
        let (a, b) = (h[(4 + s * dx) as usize] - h[4], h[(4 + 3 * s * dz) as usize] - h[4]);
        a * up[0] * up[0] + b * up[1] * up[1]
    };
    let (rise, fall) = (at(1) / e, -at(-1) / e);
    (rise > 0.6 * w.max_slope && fall > 0.6 * w.max_slope).then_some(up)
}

/// Jitter-compensated input scheduler for client-predicted walkers (`InputSchedule`).
#[derive(Debug, Default, Clone)]
pub struct InputSchedule {
    pub count: u64,
    pub seq: u32,
    pub steps: u64,
    queue: VecDeque<(WalkerInput, i64)>,
    delays: VecDeque<i64>,
    last_at: Option<u64>,
    last_due: Option<i64>,
}

const DELAYS_MAX: usize = 16;
const BUFFER_STEPS: i64 = 2;
const SLACK_STEPS: i64 = 3;

impl InputSchedule {
    pub fn take(&mut self, input: WalkerInput) -> Option<WalkerInput> {
        let Some(seq) = input.seq else {
            return Some(input);
        };
        if let Some(at) = input.step {
            self.delays.push_back(self.count as i64 - at as i64);
            if self.delays.len() > DELAYS_MAX {
                self.delays.pop_front();
            }
        }
        if seq <= self.seq || self.queue.iter().any(|(q, _)| q.seq == Some(seq)) {
            return None;
        }
        let mut due = i64::MIN;
        if let Some(at) = input.step {
            let least = self.delays.iter().copied().min().unwrap_or(0);
            let ideal = at as i64 + least + BUFFER_STEPS;
            due = match (self.last_at, self.last_due) {
                (Some(la), Some(ld)) => ld + (at as i64 - la as i64),
                _ => ideal,
            };
            if (due - ideal).abs() > SLACK_STEPS {
                due = ideal;
            }
            self.last_at = Some(at);
            self.last_due = Some(due.max(self.count as i64));
        }
        if due <= self.count as i64 && self.queue.is_empty() {
            return Some(self.walk(input));
        }
        self.queue.push_back((input, due));
        None
    }

    pub fn next(&mut self) -> Option<WalkerInput> {
        let mut out = None;
        while let Some(&(_, due)) = self.queue.front() {
            if due <= self.count as i64 {
                let (inp, _) = self.queue.pop_front().unwrap();
                out = Some(self.walk(inp));
            } else {
                break;
            }
        }
        self.count += 1;
        self.steps += 1;
        out
    }

    fn walk(&mut self, input: WalkerInput) -> WalkerInput {
        self.seq = input.seq.unwrap_or(0);
        self.steps = 0;
        input
    }
}

/// Axis-aligned ray intersection against another walker's vertical capsule.
pub fn capsule_ray(
    feet: DVec3,
    radius: f64,
    height: f64,
    origin: DVec3,
    dir: DVec3,
    length: f64,
) -> Option<f64> {
    if dir.y == 0.0 {
        let h = origin.y - feet.y;
        if h < 0.0 || h > height {
            return None;
        }
        let dy = if h < radius {
            radius - h
        } else if h > height - radius {
            h - (height - radius)
        } else {
            0.0
        };
        if dy >= radius {
            return None;
        }
        let r = (radius * radius - dy * dy).sqrt();
        let axis = if dir.x != 0.0 { 0 } else { 2 };
        let other = 2 - axis;
        let across = origin[other] - feet[other];
        if across.abs() >= r {
            return None;
        }
        let half = (r * r - across * across).sqrt();
        let along = origin[axis] - feet[axis];
        if along.abs() < half {
            return Some(0.0);
        }
        let t = if dir[axis] > 0.0 { -along - half } else { along - half };
        (t >= 0.0 && t <= length).then_some(t)
    } else {
        let rho2 = (origin.x - feet.x).powi(2) + (origin.z - feet.z).powi(2);
        if rho2 >= radius * radius {
            return None;
        }
        let k = (radius * radius - rho2).sqrt();
        let top = feet.y + height - radius + k;
        let bottom = feet.y + radius - k;
        let t = if dir.y < 0.0 {
            if origin.y < bottom {
                return None;
            }
            if origin.y > top { origin.y - top } else { 0.0 }
        } else {
            if origin.y > top {
                return None;
            }
            if origin.y < bottom { bottom - origin.y } else { 0.0 }
        };
        (t <= length).then_some(t)
    }
}

/// Whether a vertical capsule intersects an axis-aligned box `[lo, hi]`.
#[inline]
pub fn capsule_near(feet: DVec3, radius: f64, height: f64, lo: DVec3, hi: DVec3) -> bool {
    feet.x + radius > lo.x
        && feet.x - radius < hi.x
        && feet.z + radius > lo.z
        && feet.z - radius < hi.z
        && feet.y + height > lo.y
        && feet.y < hi.y
}

/// Rapier-backed walking character (player or animated actor controller).
#[derive(Debug)]
pub struct Character {
    pub state: WalkerState,
    pub body: RigidBodyHandle,
    pub collider: ColliderHandle,
    pub ghost: bool,
    /// Distant NPC optimization (`farStep`: 3 downward rays instead of 33).
    pub far: bool,
    pub spawn: Option<DVec3>,
    pub before: DVec3,
    pub schedule: InputSchedule,
    /// Its footfalls (`imprint.ts:Gait`), from its feet before and after each step ([`Self::footfalls`]).
    pub gait: crate::imprint::Gait,
}

impl Character {
    pub fn spawn(
        bodies: &mut RigidBodySet,
        colliders: &mut ColliderSet,
        origin: &FloatingOrigin,
        feet: DVec3,
        radius: f64,
        height: f64,
        step_height: f64,
        jump_height: f64,
        ghost: bool,
    ) -> Self {
        let center = feet + DVec3::new(0.0, height * 0.5, 0.0);
        let rb = RigidBodyBuilder::kinematic_position_based()
            .translation(origin.world_to_rapier(center))
            .build();
        let body = bodies.insert(rb);
        let half_h = ((height * 0.5 - radius) as f32).max(0.01);
        let col = ColliderBuilder::capsule_y(half_h, radius as f32)
            .collision_groups(rapier3d::prelude::InteractionGroups::all().with_memberships(crate::walker_contacts::WALKER))
            .friction(0.2)
            .build();
        let collider = colliders.insert_with_parent(col, body, bodies);
        Self {
            state: WalkerState::new(feet, radius, height, step_height, jump_height),
            body,
            collider,
            ghost,
            far: false,
            spawn: Some(feet),
            before: feet,
            schedule: InputSchedule::default(),
            gait: crate::imprint::Gait::default(),
        }
    }

    /// Its footfalls of the last step (after it), pushed into `out`: its feet before it and now, whether it stands.
    pub fn footfalls(&mut self, dt: f64, out: &mut Vec<crate::imprint::Stamp>) {
        self.gait.step(self.before, self.state.position, self.state.grounded, dt, out);
        self.before = self.state.position;
    }

    pub fn teleport(&mut self, bodies: &mut RigidBodySet, origin: &FloatingOrigin, feet: DVec3) {
        self.state.position = feet;
        self.before = feet;
        self.state.vy = 0.0;
        if let Some(rb) = bodies.get_mut(self.body) {
            let center = feet + DVec3::new(0.0, self.state.height * 0.5, 0.0);
            rb.set_translation(origin.world_to_rapier(center), true);
        }
    }

    /// Sync the kinematic capsule's next target translation after a walking step.
    pub fn sync_kinematic(&self, bodies: &mut RigidBodySet, origin: &FloatingOrigin) {
        if let Some(rb) = bodies.get_mut(self.body) {
            let center = self.state.position + DVec3::new(0.0, self.state.height * 0.5, 0.0);
            rb.set_next_kinematic_translation(origin.world_to_rapier(center));
        }
    }

    /// Resize the character capsule in place (for crouching/standing), after caller verified clearance.
    pub fn set_capsule_size(
        &mut self,
        bodies: &mut RigidBodySet,
        colliders: &mut ColliderSet,
        origin: &FloatingOrigin,
        height: f64,
        radius: f64,
    ) -> bool {
        if !(height > 2.0 * radius + 0.05) || !(radius > 0.02) || height > 4.0 {
            return false;
        }
        self.state.height = height;
        self.state.radius = radius;
        if let Some(col) = colliders.get_mut(self.collider) {
            col.set_shape(rapier3d::prelude::SharedShape::capsule_y(
                (height * 0.5 - radius) as f32,
                radius as f32,
            ));
        }
        if let Some(rb) = bodies.get_mut(self.body) {
            let center = self.state.position + DVec3::new(0.0, height * 0.5, 0.0);
            rb.set_translation(origin.world_to_rapier(center), true);
        }
        true
    }

    /// Apply a small horizontal nudge to a dynamic body hit by a wall ray.
    pub fn push_body(bodies: &mut RigidBodySet, target: RigidBodyHandle, dir: DVec3) {
        if let Some(rb) = bodies.get_mut(target) {
            if rb.is_dynamic() {
                rb.apply_impulse(
                    Vector::new((dir.x * 0.15) as f32, 0.0, (dir.z * 0.15) as f32),
                    true,
                );
            }
        }
    }
}
