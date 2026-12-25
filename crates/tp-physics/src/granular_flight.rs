//! The grains' flight and their deposit (`granular.ts`: `plan`, `march`, `fly`, `deposit`): a grain's parabola is planned once, to where it
//! meets static matter; there it lands, or bounces. What lands is laid as matter, a compact heap that follows the ground, or a lump kept
//! whole; it falls on beside a void, and rests on a movable body as that body's matter (Invariant #8).
//!
//! What a step does is counted: `MARCHES` points tested planning flights, `DEPOSIT_CELLS` cells laid (256 of one grain at least).

use glam::{DVec3, IVec3};
use tp_math::hypot3;
use web_time::Instant;

use crate::granular::{DEPOSIT_CELLS, Grain, Granular, MAX_GRAINS};
use crate::granular_relax::GrainWorld;
use crate::static_matter::ObjectId;

/// The points the planning of new flights tests a step at most (`MARCHES`): the grains not planned yet fly on, planned at a later step.
pub const MARCHES: i64 = 6000;
/// How far ahead a flight is planned (steps).
const HORIZON: i64 = 600;
/// What one grain lays at once at least (cells).
const LEAST_LAID: i64 = 256;

/// Where a flight meets static matter (`FlightEvent`): at the end of step `tick`, its last free point `p` and the blocked one `q`; `lost`:
/// under the world instead.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlightEvent {
    pub tick: i64,
    pub p: DVec3,
    pub q: DVec3,
    pub lost: bool,
}

/// What the grains did since the start (`stats`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlightStats {
    pub deposited: u64,
    pub lost: u64,
    /// Grains spawned, points marched planning flights, landings laid (`deposit`'s calls).
    pub spawned: u64,
    pub marched: u64,
    pub deposits: u64,
}

/// Place and speed on a ballistic segment, `t` seconds after its start (`ballistic`).
fn at(p0: DVec3, v0: DVec3, t: f64) -> DVec3 {
    DVec3::new(p0.x + v0.x * t, p0.y + v0.y * t - 4.905 * t * t, p0.z + v0.z * t)
}

/// A heap's columns around its landing cell, the nearest first (`HEAP`'s first layer, or `PIECE_FOOT`: `k` × `k` columns).
fn foot(k: i32, lo: i32) -> Vec<(i32, i32)> {
    let mut f: Vec<(i32, i32)> = (0..k).flat_map(|z| (0..k).map(move |x| (x + lo, z + lo))).collect();
    // (stable, as the oracle's `sort`: by the distance only, the order of their making kept)
    f.sort_by_key(|&(x, z)| x * x + z * z);
    f
}

/// Where a lump with nowhere to lie looks for room (`SPILL_R`, `SPILL_D`): 26 directions, level ones first, then upwards, then downwards,
/// at these distances (cells).
const SPILL_R: [f64; 14] = [2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0];

fn spill_dirs() -> impl Iterator<Item = [f64; 3]> + Clone {
    [0.0, 1.0, -1.0].into_iter().flat_map(|y| {
        (0..9).map(move |i| [f64::from(i % 3 - 1), y, f64::from(i / 3 - 1)]).filter(|d| *d != [0.0; 3])
    })
}

/// The points a plan tested (`marched`).
#[derive(Default)]
struct Marched(i64);

impl Marched {
    /// The flight of a segment (`p0`, `v0` from step `t0`) through static matter from step `from` to step `to` at most (`march`): the first
    /// step whose chord meets matter. Empty bricks of the terrain are crossed in one move.
    #[allow(clippy::too_many_arguments)]
    fn march<W: GrainWorld + ?Sized>(&mut self, w: &mut W, p0: DVec3, v0: DVec3, t0: i64, from: i64, to: i64, kill_y: f64) -> Option<FlightEvent> {
        let mut a = at(p0, v0, (from - t0) as f64 / 60.0);
        // (the last point found free: what is returned as the free one, never a point not tested)
        let mut free = a;
        for s in from..to {
            let b = at(p0, v0, (s + 1 - t0) as f64 / 60.0);
            if b.y < kill_y {
                return Some(FlightEvent { tick: s + 1, p: b, q: b, lost: true });
            }
            let d = b - a;
            let len = hypot3(d.x, d.y, d.z);
            let mut u = 0.0;
            while len > 0.0 && u < 1.0 {
                let c = a + d * u;
                if let Some(empty) = w.empty_brick(c) {
                    self.0 += 1;
                    if let Some([lo, hi]) = empty {
                        let mut exit = f64::INFINITY;
                        for k in 0..3 {
                            if d[k].abs() >= 1e-12 {
                                exit = exit.min((if d[k] > 0.0 { hi[k] } else { lo[k] } - c[k]) / d[k]);
                            }
                        }
                        let end = (u + exit.max(0.0)).min(1.0);
                        free = a + d * u.max(end - 1e-4 / len);
                        u = end + 1e-4 / len;
                        if u <= 1.0 {
                            let e = a + d * u;
                            if w.solid(e) {
                                return Some(FlightEvent { tick: s + 1, p: free, q: e, lost: false });
                            }
                            free = e;
                        }
                        continue;
                    }
                }
                let v = (u + 0.01 / len).min(1.0);
                self.0 += 1;
                let q = a + d * v;
                if w.solid(q) {
                    return Some(FlightEvent { tick: s + 1, p: free, q, lost: false });
                }
                free = q;
                u = v;
            }
            a = b;
        }
        None
    }

    /// The steps a flight may skip above the matter (`high`): marched to the first, then from the second on; `from` twice when none.
    fn high<W: GrainWorld + ?Sized>(w: &mut W, p0: DVec3, v0: DVec3, t0: i64, from: i64) -> (i64, i64) {
        let a = (from - t0) as f64 / 60.0;
        let p = at(p0, v0, a);
        let mut top = w.top([p.x, p.z], [p.x, p.z]);
        for _ in 0..2 {
            if top.is_nan() {
                break;
            }
            let level = top + 0.02;
            let d = v0.y * v0.y + 19.62 * (p0.y - level);
            if !(d >= 0.0) {
                break;
            }
            let mut rise = from;
            if !(p.y > level) {
                let r = (v0.y - d.sqrt()) / 9.81;
                if !(r > a) {
                    break;
                }
                rise = t0 + (r * 60.0).ceil() as i64;
            }
            let tau = (v0.y + d.sqrt()) / 9.81;
            let (ex, ez) = (p0.x + v0.x * tau, p0.z + v0.z * tau);
            let under = w.top([p.x.min(ex), p.z.min(ez)], [p.x.max(ex), p.z.max(ez)]);
            if under.is_nan() {
                break;
            }
            if under <= top {
                return (rise, from.max(rise).max(t0 + (tau * 60.0).floor() as i64 - 1));
            }
            top = under;
        }
        (from, from)
    }

    /// A flight planned from step `from` to step `to` (`plan`).
    #[allow(clippy::too_many_arguments)]
    fn plan<W: GrainWorld + ?Sized>(&mut self, w: &mut W, p0: DVec3, v0: DVec3, t0: i64, from: i64, to: i64, kill_y: f64) -> Option<FlightEvent> {
        let (rise, skip) = Self::high(w, p0, v0, t0, from);
        let rise = rise.min(to);
        if skip <= rise {
            return self.march(w, p0, v0, t0, from, to, kill_y);
        }
        self.march(w, p0, v0, t0, from, rise, kill_y).or_else(|| self.march(w, p0, v0, t0, skip, to, kill_y))
    }
}

/// What a step may still do (`room`, `plans`), and the movable bodies' boxes.
struct Budget {
    room: i64,
    plans: i64,
    bodies: Vec<[DVec3; 2]>,
}

impl Granular {
    /// The grains in flight, one step (`fly`): each planned once, then read again only where its flight ends, or inside a movable body.
    pub fn fly<W: GrainWorld + ?Sized>(&mut self, w: &mut W, tick: u64, kill_y: f64) {
        if self.grains.is_empty() {
            return;
        }
        let t = self.timed.then(Instant::now);
        let mut b = Budget { room: DEPOSIT_CELLS as i64, plans: MARCHES, bodies: w.movable() };
        if let Some(t) = t {
            self.flight_ms[5] += t.elapsed().as_secs_f64() * 1e3;
        }
        // (in place and in their order: those a deposit throws on come at the end of the list, flown this step too)
        let (mut kept, mut r) = (0, 0);
        while r < self.grains.len() {
            let mut g = std::mem::take(&mut self.grains[r]);
            r += 1;
            let path = if g.resting { 0 } else if g.ends.is_some_and(|e| (tick as i64) + 1 < e) { 1 } else { 2 };
            let t = self.timed.then(Instant::now);
            let still = self.fly_one(w, &mut g, tick as i64, kill_y, &mut b);
            if let Some(t) = t {
                self.flight_ms[2 + path] += t.elapsed().as_secs_f64() * 1e3;
                self.flight_steps[path] += 1;
            }
            if still {
                self.grains[kept] = g;
                kept += 1;
            }
        }
        self.grains.truncate(kept);
    }

    /// One grain's step; whether it is still a grain.
    fn fly_one<W: GrainWorld + ?Sized>(&mut self, w: &mut W, g: &mut Grain, tick: i64, kill_y: f64, b: &mut Budget) -> bool {
        // (landed and waiting: deposited when this step has room)
        if g.resting {
            return b.room <= 0 || !self.deposited(w, g, tick, b);
        }
        let (p0, v0, t0) = (g.p0, g.v0, g.t0 as i64);
        let ends = match g.ends {
            Some(e) => e,
            None => {
                if b.plans <= 0 {
                    g.due.get_or_insert(tick);
                    return true;
                }
                let mut marched = Marched::default();
                let t = self.timed.then(Instant::now);
                // (from the step it waited for a plan: its chords since then marched too)
                g.hit = marched.plan(w, p0, v0, t0, g.due.take().unwrap_or(tick), tick + HORIZON, kill_y);
                if let Some(t) = t {
                    self.flight_ms[0] += t.elapsed().as_secs_f64() * 1e3;
                }
                self.flown.marched += marched.0 as u64;
                b.plans -= marched.0;
                g.hit.map_or(tick + HORIZON, |h| h.tick)
            }
        };
        g.ends = Some(ends);
        if tick + 1 < ends {
            if !b.bodies.is_empty() {
                let p = at(p0, v0, (tick + 1 - t0) as f64 / 60.0);
                let m = DVec3::splat(0.005);
                if b.bodies.iter().any(|[lo, hi]| p.cmpge(*lo - m).all() && p.cmple(*hi + m).all()) {
                    if let Some((body, false)) = w.body(p) {
                        g.pos = p;
                        self.on_body(w, g, body, at(p0, v0, (tick - t0) as f64 / 60.0), tick);
                        return false;
                    }
                }
            }
            return true;
        }
        g.ends = None;
        // (the plan's horizon: planned again from here)
        let Some(hit) = g.hit.take() else { return true };
        if hit.lost {
            self.flown.lost += u64::from(g.count);
            return false;
        }
        // (its event read late: what follows is planned from the event's step, not from now)
        let behind = ends < tick;
        // (matter gone since the plan: planned again)
        if !w.solid(hit.q) {
            if behind {
                g.due = Some(ends);
            }
            return true;
        }
        let t = (ends - t0) as f64 / 60.0;
        g.pos = hit.p;
        g.vel = DVec3::new(v0.x, v0.y - 9.81 * t, v0.z);
        // (matter came there since the plan: back along its flight to its last free point, 30 cm at most)
        if w.solid(g.pos) {
            let speed = hypot3(g.vel.x, g.vel.y, g.vel.z).max(0.5);
            let mut t = t;
            for _ in 0..30 {
                if !(t > 0.0) {
                    break;
                }
                t = (t - 0.01 / speed).max(0.0);
                let p = at(p0, v0, t);
                if !w.solid(p) {
                    g.pos = p;
                    break;
                }
            }
        }
        // (falling onto matter: landed; blocked sideways: straight down from there, a new segment; under a roof: never a landing)
        let down = DVec3::new(g.pos.x, hit.q.y, g.pos.z);
        let roof = hit.q.y > g.pos.y + 0.002;
        if g.vel.y <= 0.0 && !roof && w.solid(down) {
            if b.room > 0 {
                return !self.deposited(w, g, tick, b);
            }
            g.rest(tick);
            return true;
        }
        g.vel.x *= -0.2;
        g.vel.z *= -0.2;
        if roof && g.vel.y > 0.0 {
            g.vel.y *= -0.2;
        } else if !w.solid(down) {
            g.pos = down;
        }
        (g.p0, g.v0, g.t0) = (g.pos, g.vel, ends as u64);
        if behind {
            g.due = Some(ends);
        }
        true
    }

    /// A landed grain laid, as much of it as the step has room for; whether it is gone: what is left rests where it landed.
    fn deposited<W: GrainWorld + ?Sized>(&mut self, w: &mut W, g: &mut Grain, tick: i64, b: &mut Budget) -> bool {
        // (what it landed on is not ready for it: it waits where it is)
        if w.waits(g.pos) {
            g.rest(tick);
            return false;
        }
        g.resting = false;
        let t = self.timed.then(Instant::now);
        let left = self.deposit(w, g, b.room.max(LEAST_LAID) as usize, tick, &b.bodies);
        if let Some(t) = t {
            self.flight_ms[1] += t.elapsed().as_secs_f64() * 1e3;
        }
        b.room -= i64::from(g.count) - left as i64;
        w.laid_at(g.pos);
        if left == 0 {
            return true;
        }
        if !g.matters.is_empty() {
            g.matters.drain(..g.count as usize - left);
            g.material = g.matters[0];
        }
        g.count = left as u32;
        g.rest(tick);
        false
    }

    /// A landed grain becomes matter of what holds it (`deposit`), `most` cells at most: returns those left for that reason. A compact heap
    /// over the 5 × 5 columns around the landing cell, each cell to the lowest of them; a piece over its own footprint. What its heap does
    /// not hold falls on beside a void, or from the nearest free place around; else it is a new heap on top, three times, then lost.
    pub fn deposit<W: GrainWorld + ?Sized>(&mut self, w: &mut W, g: &Grain, most: usize, tick: i64, bodies: &[[DVec3; 2]]) -> usize {
        self.flown.deposits += 1;
        self.deposit_at(w, g, 0, most, tick, bodies)
    }

    /// The same, the `depth`-th heap over the first.
    fn deposit_at<W: GrainWorld + ?Sized>(&mut self, w: &mut W, g: &Grain, depth: u32, most: usize, tick: i64, bodies: &[[DVec3; 2]]) -> usize {
        let around = DVec3::new(0.1, 0.2, 0.1);
        let near = bodies.iter().any(|[lo, hi]| g.pos.cmpgt(*lo - around).all() && g.pos.cmplt(*hi + around).all());
        if near {
            if let Some((body, false)) = w.body(g.pos) {
                self.on_body(w, g, body, g.pos, tick);
                return 0;
            }
        }
        let blocked = |w: &mut W, p: DVec3| w.solid(p) || (near && w.body(p).is_some());
        let n = g.count as usize;
        let matter = |i: usize| g.matters.get(i).copied().unwrap_or(g.material);
        let rest = |left: usize| if g.matters.is_empty() { vec![g.material; left] } else { g.matters[n - left..].to_vec() };
        let (bx, mut by, bz) = (g.pos.x, g.pos.y, g.pos.z);
        // (engulfed by matter that piled up around it in flight: the first level where a cell of its heap is free and supported)
        let mut up = 0;
        while up < 64 && w.solid(DVec3::new(bx, by, bz)) && !heap_open(w, bx, by, bz) {
            by += 0.01;
            up += 1;
        }
        let k = i32::from(g.piece);
        let foot = if k > 0 { foot(k, -(k >> 1)) } else { foot(5, -2) };
        let top = if k > 0 { f64::from(k) * 0.01 - 0.005 } else { 0.055 };
        let reach = if g.fell >= 1 { 100 } else { 8 };
        // (each column's landing cell: its first free cell with matter under it; `fall`: the first column with none, a void)
        let mut land = vec![f64::NAN; foot.len()];
        let mut fall = None;
        for (i, &(ox, oz)) in foot.iter().enumerate() {
            let mut p = DVec3::new(bx + f64::from(ox) * 0.01, by, bz + f64::from(oz) * 0.01);
            if blocked(w, p) {
                continue;
            }
            let mut under = false;
            for _ in 0..reach {
                under = w.solid(DVec3::new(p.x, p.y - 0.01, p.z));
                if under {
                    break;
                }
                p.y -= 0.01;
            }
            if under || w.solid(DVec3::new(p.x, p.y - 0.01, p.z)) {
                land[i] = p.y;
            } else if fall.is_none() {
                fall = Some(i);
            }
        }
        let mut left = n;
        let (mut lo, mut hi) = (IVec3::MAX, IVec3::MIN);
        while left > 0 && n - left < most {
            let mut best: Option<usize> = None;
            for i in 0..land.len() {
                if !land[i].is_nan() && best.is_none_or(|b| land[i] < land[b] - 0.005) {
                    best = Some(i);
                }
            }
            let Some(best) = best else { break };
            let low = land[best] + 0.005;
            for i in best..land.len() {
                if left == 0 || n - left >= most {
                    break;
                }
                if !(land[i] < low) {
                    continue;
                }
                let (x, y, z) = (bx + f64::from(foot[i].0) * 0.01, land[i], bz + f64::from(foot[i].1) * 0.01);
                let m = matter(n - left);
                if let Some((s, cell)) = w.place(DVec3::new(x, y, z), m) {
                    left -= 1;
                    self.relaxation.laid(s, cell);
                    // (cohesive matter set down on the terrain: nothing around it moves for it)
                    if s.is_some() || self.table.is_granular(m) {
                        self.relaxation.edit(s, cell);
                    }
                    if s.is_some() {
                        self.relaxation.zone(s, cell, cell, 8);
                    } else {
                        (lo, hi) = (lo.min(cell), hi.max(cell));
                    }
                }
                let up = DVec3::new(x, y + 0.01, z);
                land[i] = if up.y > by + top || blocked(w, up) { f64::NAN } else { up.y };
            }
        }
        if lo.x <= hi.x {
            self.relaxation.zone(None, lo, hi, 8);
        }
        self.flown.deposited += (n - left) as u64;
        if left == 0 || n - left >= most {
            return left;
        }
        if g.fell < 6 {
            if let Some(i) = fall {
                let p = DVec3::new(bx + f64::from(foot[i].0) * 0.01, by, bz + f64::from(foot[i].1) * 0.01);
                self.spawn(w, p, DVec3::ZERO, rest(left), g.piece, g.fell + 1, tick as u64);
                return 0;
            }
            if left == n || depth >= 3 {
                for r in SPILL_R {
                    let r = r * 0.01;
                    for d in spill_dirs() {
                        let q = DVec3::new(bx + d[0] * r, by + d[1] * r, bz + d[2] * r);
                        if !blocked(w, q) {
                            self.spawn(w, q, DVec3::ZERO, rest(left), g.piece, g.fell + 1, tick as u64);
                            return 0;
                        }
                    }
                }
            }
        }
        if depth < 3 {
            let matters = if g.matters.is_empty() { Vec::new() } else { rest(left) };
            let pos = DVec3::new(bx, by + if k > 0 { f64::from(k) * 0.01 } else { 0.06 }, bz);
            let more = Grain { pos, count: left as u32, matters, ..g.clone() };
            return self.deposit_at(w, &more, depth + 1, usize::MAX, tick, bodies);
        }
        self.flown.lost += left as u64;
        0
    }

    /// A grain come down on a movable body becomes its matter (`onBody`); what finds no place there falls on from `back`, six times at most.
    fn on_body<W: GrainWorld + ?Sized>(&mut self, w: &mut W, g: &Grain, body: ObjectId, back: DVec3, tick: i64) {
        let mut ms = g.cells();
        let laid = w.on_body(body, g.pos, &ms);
        self.flown.deposited += laid as u64;
        ms.drain(..laid);
        if ms.is_empty() {
            return;
        }
        if g.fell < 6 {
            self.spawn(w, back, DVec3::ZERO, ms, g.piece, g.fell + 1, tick as u64);
        } else {
            self.flown.lost += ms.len() as u64;
        }
    }

    /// A grain of the cells `ms` leaves `p` (`spawn`). With no room among the grains it lands straight below, laid at once.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn<W: GrainWorld + ?Sized>(&mut self, w: &mut W, p: DVec3, v: DVec3, ms: Vec<u8>, piece: u8, fell: u8, tick: u64) {
        let (material, count) = (ms[0], ms.len() as u32);
        let matters = if ms.iter().all(|&c| c == material) { Vec::new() } else { ms };
        let mut g = Grain { p0: p, v0: v, t0: tick, pos: p, vel: v, material, count, piece, matters, fell, ..Grain::default() };
        if !w.spawned(&g) {
            return;
        }
        self.flown.spawned += 1;
        if self.grains.len() >= MAX_GRAINS {
            for _ in 0..400 {
                if w.solid(DVec3::new(g.pos.x, g.pos.y - 0.01, g.pos.z)) {
                    break;
                }
                g.pos.y -= 0.01;
            }
            let bodies = w.movable();
            self.deposit(w, &g, usize::MAX, tick as i64, &bodies);
            return;
        }
        g.id = self.grain_id();
        self.grains.push(g);
    }
}

/// Whether a cell of the 5 × 5 heap around (x, z) at level y is free and supported (`heapOpen`).
fn heap_open<W: GrainWorld + ?Sized>(w: &mut W, x0: f64, y: f64, z0: f64) -> bool {
    for z in -2..=2 {
        for x in -2..=2 {
            let (px, pz) = (x0 + f64::from(x) * 0.01, z0 + f64::from(z) * 0.01);
            if !w.solid(DVec3::new(px, y, pz)) && w.solid(DVec3::new(px, y - 0.01, pz)) {
                return true;
            }
        }
    }
    false
}
