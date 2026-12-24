//! What a walker goes over without stopping, where its game lets it (`Moves::traverse`): a stride onto something, a step over something thin. It sees it
//! before it touches it, and its way is one curve, from the pace it had to the pace it had; its feet are the drawing's to put down
//! (`tp_world::model_actors`), where this tells ([`Cross`]). What this does not read is left to `walker_moves`, as before.
//!
//! Its position meanwhile is that of its body, not over the matter as a walker's: the hips of one who steps over a wall hardly rise.

use glam::DVec3;

use crate::walker::{WITHIN, WalkerQueries, WalkerState};
use crate::walker_moves::{Medium, standing, way};

/// How it goes over something.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gesture {
    /// Onto it: one foot on it, the leg pushes, the other foot farther on.
    Stride,
    /// Over it, one leg then the other.
    StepOver,
}

/// A gesture its game lets a walker make: over what height (m over its feet), what thickness (m), at what pace (m/s), each from and to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Traverse {
    pub gesture: Gesture,
    pub height: [f64; 2],
    pub thick: [f64; 2],
    pub pace: [f64; 2],
}

/// The gestures a walker may be given at most, the first that fits taken.
pub const TRAVERSES: usize = 4;
/// What each may be given at most: a higher step is for the hands, a thicker wall for two strides.
pub const CROSSED_HEIGHT: f64 = 0.75;
pub const CROSSED_THICK: f64 = 0.45;

/// A walker on its way over something.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cross {
    pub gesture: Gesture,
    /// Its feet when it began, and the way it goes (a unit vector).
    pub from: DVec3,
    pub dir: [f64; 2],
    /// From there along the ground (m): to the face of what it goes over, its thickness (as far as it was looked at), to the end.
    pub face: f64,
    pub thick: f64,
    pub long: f64,
    /// Over where it began (m): the top, and the ground where it ends.
    pub high: f64,
    pub lands: f64,
    /// Its pace (m/s), and how far it has come.
    pub pace: f64,
    pub gone: f64,
    /// Which of its legs goes first, where it is told: by the server's world, whose stride it began in.
    pub first: Option<u8>,
}

/// How far ahead it begins: the faster it goes, the farther (m, m a m/s), from and to (m). At a walk, a step before it.
const SEES: [f64; 4] = [0.045, 0.237, 0.35, 1.35];
/// How far past the face it is when a stride ends, past the far side when a step over ends (m).
const ONTO: f64 = 0.5;
const PAST: f64 = 0.45;
/// How far before the face its body begins to rise in a stride, at a walk (its first foot on it already, the other pushing) and at a run (m).
const RISES: [f64; 2] = [0.04, 0.22];
/// How much its hips rise to step over something, at a walk (its legs apart: they come down) and at a run (m).
const HIPS: [f64; 2] = [-0.02, 0.12];
/// The least pace of a gesture (m/s), and the most: by the room it had to begin in (m/s, m/s a m).
const PACES: [f64; 3] = [1.0, 1.6, 3.4];
/// The share of its pace it loses to go over something a metre high, and onto it: at a walk, at a run.
const SLOWER_OVER: [f64; 2] = [0.5, 0.4];
const SLOWER_ONTO: [f64; 2] = [0.3, 0.0];
/// The steps on its feet between two gestures.
const RESTS: u32 = 10;

fn smooth(k: f64) -> f64 {
    let k = k.clamp(0.0, 1.0);
    k * k * (3.0 - 2.0 * k)
}

/// Between what it is at a walk and at a run.
fn by_pace([walk, run]: [f64; 2], pace: f64) -> f64 {
    walk + (run - walk) * ((pace - 1.5) / 2.7).clamp(0.0, 1.0)
}

impl Cross {
    /// How far it is, 0 to 1.
    pub fn share(&self) -> f64 {
        (self.gone / self.long).clamp(0.0, 1.0)
    }

    /// How high its body is over where it began, `x` m along its way.
    pub fn rises(&self, x: f64) -> f64 {
        match self.gesture {
            Gesture::Stride => {
                let from = (self.face - by_pace(RISES, self.pace)).max(0.0);
                self.lands * smooth((x - from) / (self.long - from))
            }
            Gesture::StepOver => {
                let up = by_pace(HIPS, self.pace);
                let middle = self.face + 0.5 * self.thick;
                let bell = if x < middle { smooth(x / middle) } else { smooth((self.long - x) / (self.long - middle)) };
                up * bell + self.lands * smooth((x - middle) / (self.long - middle))
            }
        }
    }

    /// A place `along` its way, `high` over where it began and `aside` of it (m; to its left).
    pub fn at(&self, along: f64, high: f64, aside: f64) -> DVec3 {
        self.from + way(self.dir) * along + way([self.dir[1], -self.dir[0]]) * aside + DVec3::Y * high
    }
}

/// On its feet, before its step: whether it begins to go over what is before it.
pub(crate) fn begins(w: &mut WalkerState, q: &mut impl WalkerQueries) -> bool {
    if !w.grounded || w.steep.is_some() {
        w.moves.rested = 0;
        return false;
    }
    w.moves.rested = w.moves.rested.saturating_add(1);
    let [x, z] = w.input.move_xz;
    let l = (x * x + z * z).sqrt();
    let pace = l * w.input.speed;
    if w.input.jump || pace < 0.5 || w.moves.rested < RESTS || w.moves.traverse.iter().flatten().all(|t| !(t.pace[0]..=t.pace[1]).contains(&pace)) {
        return false;
    }
    let Some(cross) = before(w, q, [x / l, z / l], pace) else { return false };
    (w.moves.cross, w.moves.medium, w.moves.wall, w.moves.pressed, w.moves.rested) = (Some(cross), Medium::Crossing, None, 0, 0);
    (w.grounded, w.steep, w.beside) = (false, None, None);
    true
}

/// What is before it read: where its face is, how high, how thick, what is behind; and the first gesture given that goes over it.
fn before(w: &WalkerState, q: &mut impl WalkerQueries, dir: [f64; 2], pace: f64) -> Option<Cross> {
    let r = w.radius;
    let sees = (SEES[0] + SEES[1] * pace).clamp(SEES[2], SEES[3]);
    let (to, side) = (way(dir), way([dir[1], -dir[0]]));
    let end = w.position + to * (sees + 1.5 * CROSSED_THICK + PAST + 0.3);
    let m = DVec3::new(r + 0.15, 0.0, r + 0.15);
    q.over(w.position.min(end) - m - DVec3::Y * 0.6, w.position.max(end) + m + DVec3::Y * (w.height + CROSSED_HEIGHT + 0.2));
    // Its face, met by its shoulders and its middle alike, no more than at 45 degrees.
    let low = w.step_height + 0.02;
    let hits = [0.0, -0.75, 0.75].map(|s| q.ray(w.position + side * (s * r) + DVec3::Y * low, to, sees, true).filter(|&t| t > WITHIN));
    let [Some(middle), Some(a), Some(b)] = hits else { return None };
    if (a - b).abs() > 1.5 * r {
        return None;
    }
    let face = middle.min(a).min(b);
    // (met aslant, it is the thicker on its way)
    let aslant = 1.0 / (1.0 + ((a - b) / (1.5 * r)).powi(2)).sqrt();
    let over = CROSSED_HEIGHT + 0.1;
    // (how high what stands there is; within it already: higher than it goes over)
    let mut top = |along: f64, s: f64| match q.ray(w.position + to * along + side * (s * r) + DVec3::Y * over, DVec3::NEG_Y, over + 0.6, true) {
        Some(t) if t > WITHIN => Some(over - t),
        Some(_) => Some(f64::INFINITY),
        None => None,
    };
    // (a slope is walked up: level before its face)
    if top((face - 0.15).max(0.0), 0.0).is_none_or(|h| h > 0.2) {
        return None;
    }
    let mut high = f64::NEG_INFINITY;
    for along in [0.02, 0.06, 0.1] {
        high = [0.0, -0.6, 0.6].into_iter().filter_map(|s| top(middle + along, s)).fold(high, f64::max);
    }
    let thick = (1..).map(|k| 0.02 * k as f64).take_while(|t| *t <= CROSSED_THICK / aslant + 0.05).find(|&t| top(middle + t, 0.0).is_none_or(|h| h < high - 0.25)).unwrap_or(f64::INFINITY);
    let fits = |t: &&Traverse| (t.height[0]..=t.height[1]).contains(&(high - 0.005)) && (t.thick[0]..=t.thick[1]).contains(&(thick * aslant)) && (t.pace[0]..=t.pace[1]).contains(&pace);
    w.moves.traverse.iter().flatten().filter(fits).find_map(|t| {
        let long = match t.gesture {
            Gesture::Stride => middle + ONTO,
            Gesture::StepOver => middle + thick + PAST,
        };
        let level = if t.gesture == Gesture::Stride { high } else { 0.0 };
        // (a place to stand where it ends, on what it goes onto or behind it)
        let place = w.position + to * long + DVec3::Y * level;
        let lands = standing(w, q, place, dir, r)?.y - w.position.y;
        if (lands - level).abs() > if t.gesture == Gesture::Stride { 0.15 } else { w.step_height } {
            return None;
        }
        // (its body's room all the way, over the top and up to its head where it goes)
        let up = lands.max(0.0);
        let free = [high.max(lands) + 0.14, 0.5 * (high + 0.14 + w.height), w.height - 0.08, up + w.height - 0.05].into_iter().all(|h| {
            [-0.75, 0.0, 0.75].into_iter().all(|s| q.ray(w.position + side * (s * r) + DVec3::Y * h, to, long + r, true).is_none())
        });
        let slower = 1.0 - high * by_pace(if t.gesture == Gesture::StepOver { SLOWER_OVER } else { SLOWER_ONTO }, pace);
        let pace = (pace * slower).max(PACES[0]).min(PACES[1] + PACES[2] * (face - r).max(0.0));
        (free && q.ray(w.position + DVec3::Y * (w.height - 0.1), DVec3::Y, up + 0.1, true).is_none())
            .then_some(Cross { gesture: t.gesture, from: w.position, dir, face: middle, thick: thick.min(1.0), long, high, lands, pace, gone: 0.0, first: None })
    })
}

/// A step of its way over what it goes over.
pub(crate) fn step(w: &mut WalkerState, dt: f64) {
    let Some(c) = w.moves.cross.as_mut() else { return };
    let was = *c;
    // (its pace is along its curve: it slows as it rises)
    let slope = (c.rises(c.gone + 0.02) - c.rises(c.gone - 0.02)) / 0.04;
    c.gone = (c.gone + c.pace * dt / (1.0 + slope * slope).sqrt()).min(c.long);
    // (moved by what it goes in this step, as over a ledge)
    let by = way(c.dir) * (c.gone - was.gone) + DVec3::Y * (c.rises(c.gone) - c.rises(was.gone));
    let ends = c.gone >= c.long;
    w.position += by;
    w.vy = by.y / dt;
    if ends {
        (w.vy, w.grounded, w.moves.left) = (0.0, true, w.position.y);
        (w.moves.cross, w.moves.medium) = (None, Medium::Ground);
    }
}
