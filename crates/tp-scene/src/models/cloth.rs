//! A model's cloth (`cloth`, `docs/architecture/characters.md`): a part of it that hangs, a skirt, a cape, drawn by a small grid of nodes simulated on the
//! GPU (`tp_render::cloth`). It is an appearance alone: its cells leave the model's parts as the model is read, so that the world never has them; it
//! stops no blow, no query meets it, nothing of it is sent.
//!
//! Here, what does not change: the grid laid on its cells at rest, each corner of its surface told by its place on that grid, and the capsules of the
//! limbs it rests on.

use std::f64::consts::PI;

use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};

use super::cells::{GridBox, each_cell, pack_part, pivots};
use super::skin::{Shares, SkinFace, Surface};
use super::{ModelData, ModelPartData, base64, brick_key};
use crate::error::SceneError;

/// The nodes a grid has at most (the simulation's workgroup holds two numbers of 16 bytes a node in 16 KB), and the capsules it is held off.
pub const MAX_NODES: usize = 512;
pub const MAX_CAPSULES: usize = 16;
/// The nodes it has across, or down, at most.
pub const MAX_WIDE: usize = 64;

/// A part of a model that is cloth.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ClothSpec {
    /// The part's name (its bone's), or the name of a material of the model's file: the cells it colours.
    pub part: String,
    /// The part that carries its top (by default, its own parent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin: Option<String>,
    /// Its nodes, around (or across) and down.
    #[serde(default = "grid")]
    pub grid: [usize; 2],
    /// How little it stretches and folds, 0 to 1.
    #[serde(default = "stiffness")]
    pub stiffness: f64,
    /// How soon its swing dies, 0 to 1.
    #[serde(default = "damping")]
    pub damping: f64,
    /// How much it keeps the shape it was made with, 0 (it only hangs) to 1 (by default 0.15 for one that goes all the way round, a skirt's flare,
    /// 0.02 for a sheet, which hangs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<f64>,
    /// How much of its wearer's moves it lags behind, 0 (carried along) to 1.
    #[serde(default = "inertia")]
    pub inertia: f64,
    /// How much the wind takes it, 0 to 1.
    #[serde(default = "wind")]
    pub wind: f64,
    /// The parts it rests on (by default, those nearest it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collide: Option<Vec<String>>,
    /// Whether it goes all the way round (by default, as its cells say).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closed: Option<bool>,
}

fn grid() -> [usize; 2] {
    [24, 10]
}
fn stiffness() -> f64 {
    0.8
}
fn damping() -> f64 {
    0.1
}
fn inertia() -> f64 {
    0.6
}
fn wind() -> f64 {
    0.3
}

/// A cloth taken out of a model's parts: what was asked of it, the part that carries it, its cells.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Garment {
    pub cloth: ClothSpec,
    /// The index of the part that carries it.
    pub pin: usize,
    pub cells: ModelPartData,
    /// Independent hanging columns, attached at the first row and free at the tips.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub strands: bool,
}

/// The part of `d` that `c` names and the one that carries it, when it can be cloth.
pub fn check(d: &ModelData, c: &ClothSpec) -> Result<(usize, usize), SceneError> {
    let bad = |why: String| SceneError::validation(format!("cloth {}: {why}", c.part));
    let names = || d.parts.iter().map(|p| p.name.clone()).collect::<Vec<_>>().join(", ");
    let of = d.parts.iter().position(|p| p.name == c.part).ok_or_else(|| bad(format!("no such part ({})", names())))?;
    let pin = match &c.pin {
        Some(n) => d.parts.iter().position(|p| &p.name == n).ok_or_else(|| bad(format!("pin: no part {n} ({})", names())))?,
        None => usize::try_from(d.parts[of].parent).map_err(|_| bad("pin: the part that carries it expected".into()))?,
    };
    check_parameters(d, c, pin == of)?;
    Ok((of, pin))
}

fn check_parameters(d: &ModelData, c: &ClothSpec, self_pin: bool) -> Result<(), SceneError> {
    let bad = |why: String| SceneError::validation(format!("cloth {}: {why}", c.part));
    let names = || d.parts.iter().map(|p| p.name.clone()).collect::<Vec<_>>().join(", ");
    let [nu, nv] = c.grid;
    if self_pin || !(3..=MAX_WIDE).contains(&nu) || !(3..=MAX_WIDE).contains(&nv) || nu * nv > MAX_NODES {
        return Err(bad(format!("grid: [3 to {MAX_WIDE}, 3 to {MAX_WIDE}], {MAX_NODES} nodes at most, carried by another part")));
    }
    for (name, v) in [("stiffness", c.stiffness), ("damping", c.damping), ("shape", c.shape.unwrap_or(0.0)), ("inertia", c.inertia), ("wind", c.wind)] {
        if !(0.0..=1.0).contains(&v) {
            return Err(bad(format!("{name}: 0 to 1 expected")));
        }
    }
    if let Some(n) = c.collide.iter().flatten().find(|n| !d.parts.iter().any(|p| &&p.name == n)) {
        return Err(bad(format!("collide: no part {n} ({})", names())));
    }
    Ok(())
}

/// Check an additional garment's parameters and carrying part before attaching
/// it to a prepared model. Its cells use the model's existing colour indices.
pub fn check_garment(d: &ModelData, g: &Garment) -> Result<(), SceneError> {
    let c = &g.cloth;
    let bad = |why: &str| SceneError::validation(format!("cloth {}: {why}", c.part));
    let pin = d.parts.get(g.pin).ok_or_else(|| bad("missing carrying part"))?;
    if c.pin.as_ref().is_some_and(|n| n != &pin.name) {
        return Err(bad("pin does not match carrying part"));
    }
    if c.part.is_empty() || c.part.contains('/') || c.part != g.cells.name
        || d.parts.iter().any(|p| p.name == c.part) || d.garments.iter().any(|p| p.cells.name == c.part)
    {
        return Err(bad("expected a unique matching part name"));
    }
    if g.strands && c.closed == Some(true) {
        return Err(bad("strands require an open grid"));
    }
    if (0..3).any(|axis| g.cells.dims[axis] <= 0 || g.cells.lo[axis].checked_add(g.cells.dims[axis]).is_none()) {
        return Err(bad("invalid cell bounds"));
    }
    check_parameters(d, c, false)
}

/// Attach a visual layer without renumbering the skeleton or touching its physics.
pub fn attach_garment(d: &mut ModelData, g: Garment) -> Result<(), SceneError> {
    check_garment(d, &g)?;
    d.garments.push(g);
    d.forget_bricks();
    Ok(())
}

/// Remove a visual layer, invalidating the cached whole-model volume.
pub fn detach_garment(d: &mut ModelData, part: &str) -> Option<Garment> {
    let i = d.garments.iter().position(|g| g.cells.name == part)?;
    d.forget_bricks();
    Some(d.garments.remove(i))
}

/// `cloth`: each part named taken out of the model's parts into its garments (the parts after it numbered again, those it carried given to its parent).
pub fn take_out(d: &mut ModelData, cloth: Vec<ClothSpec>) -> Result<(), SceneError> {
    for c in cloth {
        let (of, pin) = check(d, &c)?;
        let cells = d.parts.remove(of);
        let moved = |p: i32| match p {
            p if p == of as i32 => cells.parent - i32::from(cells.parent > of as i32),
            p if p > of as i32 => p - 1,
            p => p,
        };
        for p in &mut d.parts {
            p.parent = moved(p.parent);
        }
        for g in &mut d.garments {
            g.pin = moved(g.pin as i32).max(0) as usize;
        }
        let pin = moved(pin as i32) as usize;
        d.garments.push(Garment { cloth: c, pin, cells, strands: false });
        d.forget_bricks();
    }
    Ok(())
}

/// The cells of `d` that `is` (by their index in its box) says are cloth `c`'s, a part of its own under the part that carries it: what a material of
/// its file coloured.
pub(crate) fn part_of_material(d: &mut ModelData, c: &ClothSpec, is: &dyn Fn(usize) -> bool) -> Result<(), SceneError> {
    let pin = c.pin.as_ref().and_then(|n| d.parts.iter().position(|p| &p.name == n));
    let pin = pin.ok_or_else(|| SceneError::validation(format!("cloth {}: pin: the part that carries it expected", c.part)))?;
    let bounds = GridBox { dims: d.dims };
    let mut mine: Vec<([i32; 3], u8)> = Vec::new();
    for p in 0..d.parts.len() {
        let mut left: Vec<([i32; 3], u8)> = Vec::new();
        let before = mine.len();
        each_cell(d, p, |at, colour| if bounds.at(at).is_some_and(is) { mine.push((at, colour)) } else { left.push((at, colour)) });
        // (a part that would have none left keeps its cells: a joint of the body hangs from it)
        if left.is_empty() {
            mine.truncate(before);
        } else if mine.len() > before {
            d.parts[p] = pack_part(&d.parts[p], &left);
        }
    }
    let of = ModelPartData { name: c.part.clone(), bone: d.parts[pin].bone, parent: pin as i32, ..d.parts[pin].clone() };
    d.parts.push(pack_part(&of, &mine));
    d.forget_bricks();
    Ok(())
}

impl Garment {
    /// Its cells in the model's box: `f(cell, colour)`.
    pub fn each(&self, mut f: impl FnMut([i32; 3], u8)) {
        let lo = self.cells.lo;
        for (key, runs) in &self.cells.bricks {
            let mut cells = Box::new([0u8; tp_voxel::BRICK_CELLS]);
            tp_voxel::decode_brick_rle(&base64(runs), &mut cells);
            let b = [(key & 1023) as i32 * 16 + lo[0], ((key >> 10) & 1023) as i32 * 16 + lo[1], (key >> 20) as i32 * 16 + lo[2]];
            for (i, &c) in cells.iter().enumerate() {
                if c != 0 {
                    f([b[0] + (i & 15) as i32, b[1] + ((i >> 4) & 15) as i32, b[2] + (i >> 8) as i32], c);
                }
            }
        }
    }
}

/// Every cell of a model's garments, at its place in a whole model's bricks.
pub(crate) fn lay_whole(d: &ModelData, m: &mut rustc_hash::FxHashMap<u32, Box<[u8; tp_voxel::BRICK_CELLS]>>) {
    for g in &d.garments {
        g.each(|[x, y, z], c| {
            let b = m.entry(brick_key(x >> 4, y >> 4, z >> 4)).or_insert_with(|| Box::new([0; tp_voxel::BRICK_CELLS]));
            b[((x & 15) + 16 * ((y & 15) + 16 * (z & 15))) as usize] = c;
        });
    }
}

/// A limb as a cloth meets it: a ball rolled from `a` to `b` (cells of the model's box), its radius from `ra` to `rb`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Capsule {
    pub part: usize,
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub ra: f64,
    pub rb: f64,
}

impl Capsule {
    /// How far `p` is from its axis, and its radius there.
    pub fn away(&self, p: [f64; 3]) -> (f64, f64) {
        let ab = sub(self.b, self.a);
        let t = (dot(sub(p, self.a), ab) / dot(ab, ab).max(1e-9)).clamp(0.0, 1.0);
        let c = [0, 1, 2].map(|k| self.a[k] + ab[k] * t);
        (len(sub(p, c)), self.ra + (self.rb - self.ra) * t)
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn len(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = len(a).max(1e-9);
    a.map(|v| v / l)
}
/// The value a share `q` of `v` is under.
fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// The capsules of part `p`: from its joint to the next one (or its far end), as wide as its cells there; several side by side where it is flat (a chest).
pub fn capsules_of(d: &ModelData, p: usize) -> Vec<Capsule> {
    let heads = pivots(d);
    let mut cells: Vec<[f64; 3]> = Vec::new();
    each_cell(d, p, |c, _| cells.push(c.map(|v| v as f64 + 0.5)));
    if cells.len() < 8 {
        return Vec::new();
    }
    let middle = [0, 1, 2].map(|a| cells.iter().map(|c| c[a]).sum::<f64>() / cells.len() as f64);
    let from = heads[p].unwrap_or_else(|| {
        // (a root: from its far end away from what it carries, straight through its middle)
        let low = cells.iter().map(|c| c[1]).fold(f64::INFINITY, f64::min);
        [middle[0], low, middle[2]]
    });
    // (the next joint: of the parts it carries, the farthest along its own way; none: its far end)
    let way = unit(sub(middle, from));
    let next = (0..d.parts.len())
        .filter(|&c| d.parts[c].parent == p as i32)
        .filter_map(|c| heads[c])
        .filter(|h| dot(sub(*h, from), way) > 0.5 * len(sub(middle, from)))
        .max_by(|a, b| dot(sub(*a, from), way).total_cmp(&dot(sub(*b, from), way)));
    let far = cells.iter().map(|c| dot(sub(*c, from), way)).fold(0.0, f64::max);
    let to = next.unwrap_or_else(|| [0, 1, 2].map(|a| from[a] + way[a] * far));
    // (longer than it is wide: its cells are fewer than a trunk's of its length has)
    let l = len(sub(to, from)).max(1.0);
    let limb = heads[p].is_some() && cells.len() as f64 / l < 0.6 * l * l;
    let mut all = fit(p, &cells, from, to, limb);
    // (a limb's round end is in the part it turns about; a root's has nothing under it: it starts a radius up, for its end to be its cells'. A ball as wide as the
    // hips hung between the thighs, and the back of a skirt slid up over it as its wearer crouched)
    if heads[p].is_none() {
        for c in &mut all {
            let t = (c.ra / len(sub(c.b, c.a)).max(1e-9)).min(0.8);
            (c.a, c.ra) = ([0, 1, 2].map(|k| c.a[k] + (c.b[k] - c.a[k]) * t), c.ra + (c.rb - c.ra) * t);
        }
    }
    all
}

/// The capsules around `cells` from `from` to `to`, carried by part `p`; `limb`: an arm, a leg, longer than it is wide.
fn fit(p: usize, cells: &[[f64; 3]], from: [f64; 3], to: [f64; 3], limb: bool) -> Vec<Capsule> {
    let axis = sub(to, from);
    let l = len(axis);
    if l < 1.0 {
        return Vec::new();
    }
    let w = unit(axis);
    let e1 = unit(if w[0].abs() < 0.8 { cross(w, [1.0, 0.0, 0.0]) } else { cross(w, [0.0, 0.0, 1.0]) });
    let e2 = cross(w, e1);
    // (its section: the way it is widest, from the spread of its cells around the axis)
    let flat: Vec<(f64, f64, f64)> = cells
        .iter()
        .map(|c| {
            let o = sub(*c, from);
            (dot(o, w) / l, dot(o, e1), dot(o, e2))
        })
        .filter(|c| (-0.1..=1.1).contains(&c.0))
        .collect();
    if flat.len() < 8 {
        return Vec::new();
    }
    let n = flat.len() as f64;
    let (m1, m2) = (flat.iter().map(|c| c.1).sum::<f64>() / n, flat.iter().map(|c| c.2).sum::<f64>() / n);
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for c in &flat {
        xx += (c.1 - m1) * (c.1 - m1);
        xy += (c.1 - m1) * (c.2 - m2);
        yy += (c.2 - m2) * (c.2 - m2);
    }
    let turn = 0.5 * (2.0 * xy).atan2(xx - yy);
    let (cs, sn) = (turn.cos(), turn.sin());
    let section: Vec<(f64, f64, f64)> = flat.iter().map(|c| (c.0, (c.1 - m1) * cs + (c.2 - m2) * sn, (c.2 - m2) * cs - (c.1 - m1) * sn)).collect();
    // (half its width each way near each of its ends: how far its side is, slice by slice, the widest few left out)
    let half = |lo: f64, hi: f64| -> [f64; 2] {
        let slices = ((hi - lo) * l).ceil().max(1.0) as usize;
        let mut most = vec![[0.0f64; 2]; slices];
        for c in section.iter().filter(|c| c.0 >= lo && c.0 < hi) {
            let m = &mut most[(((c.0 - lo) * l) as usize).min(slices - 1)];
            *m = [m[0].max(c.1.abs()), m[1].max(c.2.abs())];
        }
        [0, 1].map(|a| quantile(&mut most.iter().map(|m| m[a]).filter(|v| *v > 0.0).collect::<Vec<_>>(), 0.75) + 0.5)
    };
    let (top, low) = (half(0.1, 0.45), half(0.55, 0.95));
    let place = |t: f64, side: f64| {
        let (u, v) = (m1 + side * cs, m2 + side * sn);
        [0, 1, 2].map(|a| from[a] + axis[a] * t + e1[a] * u + e2[a] * v)
    };
    let (wide, deep) = (0.5 * (top[0] + low[0]), 0.5 * (top[1] + low[1]));
    // (its widths told near a quarter and three quarters of its way: carried on toward its ends, little past the wider: a thigh's root is the hip's)
    let ends = |a: f64, b: f64| ((a - 0.3 * (b - a)).clamp(0.5 * a, 1.05 * a), (b + 0.3 * (b - a)).clamp(0.5 * b, 1.05 * b));
    // (two side by side, and one between them where they would leave a hollow down its middle)
    let one = wide <= 1.15 * deep;
    let lanes: &[f64] = if one { &[0.0] } else if wide > 1.35 * deep { &[-1.0, 0.0, 1.0] } else { &[-1.0, 1.0] };
    // (a limb's root, as wide as the body it comes out of, turns in it: no wider than the rest of it by a third)
    let root = |(ra, rb): (f64, f64)| if limb { (ra.min(1.35 * rb), rb) } else { (ra, rb) };
    let (ra, rb) = root(if one { ends(0.5 * (top[0] + top[1]), 0.5 * (low[0] + low[1])) } else { ends(top[1], low[1]) });
    lanes
        .iter()
        .map(|side| {
            let off = |h: [f64; 2], r: f64| if one { 0.0 } else { side * (h[0] - r).max(0.0) };
            Capsule { part: p, a: place(0.0, off(top, ra)), b: place(1.0, off(low, rb)), ra, rb }
        })
        .collect()
}

/// A node of a cloth at rest, in the cells of the model's box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Node {
    pub at: [f64; 3],
    /// Out of its wearer.
    pub out: [f64; 3],
    /// How far it is from the node that carries it, down its column (0: carried itself).
    pub down: f64,
}

/// A corner of a cloth's surface: where it is at rest (cells of the model's box), its place on the grid (nodes, from the first).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ClothCorner {
    pub at: [f32; 3],
    pub u: f32,
    pub v: f32,
    pub pad: [f32; 3],
}

/// A cloth at rest.
#[derive(Debug, Clone)]
pub struct ClothRest {
    /// Around (or across) and down.
    pub grid: [usize; 2],
    pub closed: bool,
    /// Row by row, the carried one first.
    pub nodes: Vec<Node>,
    pub capsules: Vec<Capsule>,
    /// For each node, how near each capsule's axis it may come (cells): its radius and the cloth's, or what it was at rest where it is worn closer.
    pub clear: Vec<f32>,
    /// Half its thickness (cells).
    pub half: f64,
    pub corners: Vec<ClothCorner>,
    /// Its faces: `look` their matter, their stored normal and in place of a part 0, or 1 for those that look to its wearer.
    pub faces: Vec<SkinFace>,
    /// How its wearer's skin moves under each node of its first row: it is sewn there, and follows the skin as it bends.
    pub sewn: Vec<Shares>,
    /// How many of its wearer's other garments it is worn over.
    pub over: usize,
}

/// A garment as another over it meets it: capsules down its middle, carried as it is by the part it hangs from (where it is at rest, near enough: it
/// swings little beside the one it holds off).
fn capsules_of_garment(g: &Garment) -> Vec<Capsule> {
    let mut cells: Vec<[f64; 3]> = Vec::new();
    g.each(|c, _| cells.push(c.map(|v| v as f64 + 0.5)));
    if cells.len() < 8 {
        return Vec::new();
    }
    let middle = [0, 2].map(|a| cells.iter().map(|c| c[a]).sum::<f64>() / cells.len() as f64);
    let (lo, hi) = cells.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, c| (m.0.min(c[1]), m.1.max(c[1])));
    fit(g.pin, &cells, [middle[0], hi, middle[1]], [middle[0], lo, middle[1]], false)
}

/// Whether garment `a` is worn over garment `b`: farther from their wearer's middle (`axis`, x and z) wherever both are.
fn over(a: &Garment, b: &Garment, axis: [f64; 2]) -> bool {
    let map = |g: &Garment| {
        let mut m: rustc_hash::FxHashMap<(i32, i32), (f64, f64)> = rustc_hash::FxHashMap::default();
        g.each(|c, _| {
            let (x, z) = (c[0] as f64 + 0.5 - axis[0], c[2] as f64 + 0.5 - axis[1]);
            let e = m.entry((c[1] / 4, (x.atan2(z) / (2.0 * PI) * 24.0).floor() as i32)).or_insert((0.0, 0.0));
            (e.0, e.1) = (e.0 + x.hypot(z), e.1 + 1.0);
        });
        m
    };
    let (a, b) = (map(a), map(b));
    let (mut out, mut both) = (0, 0);
    for (k, r) in &a {
        if let Some(s) = b.get(k) {
            both += 1;
            out += usize::from(r.0 / r.1 > s.0 / s.1);
        }
    }
    both > 2 && 2 * out > both
}

/// What is left between a limb and the cloth over it (cells): a limb's skin bulges past its rigid part by as much where it bends.
const GAP: f64 = 1.0;

/// Cloth `g` of model `d` at rest: `entries` each colour's entry of the world's palette, `smooth` whether an entry is lit by its stored normal.
pub fn rest(d: &ModelData, g: &Garment, entries: &[u8; 256], smooth: &dyn Fn(u8) -> bool) -> Option<ClothRest> {
    let [nu, nv] = g.cloth.grid;
    let mut cells: Vec<([i32; 3], u8)> = Vec::new();
    g.each(|c, colour| cells.push((c, colour)));
    cells.sort_unstable();
    if cells.len() < 8 {
        return None;
    }
    // (around the part that carries it: the middle of its cells)
    let (mut axis, mut n) = ([0.0f64; 2], 0.0f64);
    each_cell(d, g.pin, |c, _| {
        axis[0] += c[0] as f64 + 0.5;
        axis[1] += c[2] as f64 + 0.5;
        n += 1.0;
    });
    let axis = axis.map(|v| v / n.max(1.0));
    let angle = |x: f64, z: f64| (x - axis[0]).atan2(z - axis[1]).rem_euclid(2.0 * PI);
    // All the way round, or from one side to the other of its widest gap.
    const SECTORS: usize = 72;
    let mut held = [false; SECTORS];
    for (c, _) in &cells {
        let a = angle(c[0] as f64 + 0.5, c[2] as f64 + 0.5);
        held[((a / (2.0 * PI) * SECTORS as f64) as usize).min(SECTORS - 1)] = true;
    }
    let (mut gap, mut open_at) = (0, 0);
    for s in 0..SECTORS {
        let l = (0..SECTORS).take_while(|i| !held[(s + i) % SECTORS]).count();
        if l > gap {
            (gap, open_at) = (l, s + l);
        }
    }
    let closed = !g.strands && g.cloth.closed.unwrap_or(gap <= 2);
    // Where a point is across it, in itself: its angle round its wearer, or along its own width where it hangs on one side (a cape is a sheet: seen
    // from its wearer's middle, its top, near, would be wider than its foot).
    let first = (open_at % SECTORS) as f64 / SECTORS as f64 * 2.0 * PI;
    let sheet = !closed && gap * 9 >= SECTORS * 4;
    let wide = {
        let m = [0, 2].map(|a| cells.iter().map(|(c, _)| c[a] as f64).sum::<f64>() / cells.len() as f64);
        let (mut xx, mut xz, mut zz) = (0.0, 0.0, 0.0);
        for (c, _) in &cells {
            let (x, z) = (c[0] as f64 - m[0], c[2] as f64 - m[1]);
            (xx, xz, zz) = (xx + x * x, xz + x * z, zz + z * z);
        }
        0.5 * (2.0 * xz).atan2(xx - zz)
    };
    let along = |x: f64, z: f64| match (closed, sheet) {
        (true, _) => angle(x, z),
        (_, true) => x * wide.cos() + z * wide.sin(),
        _ => (angle(x, z) - first).rem_euclid(2.0 * PI),
    };
    let at: Vec<(f64, f64)> = cells.iter().map(|(c, _)| (along(c[0] as f64 + 0.5, c[2] as f64 + 0.5), c[1] as f64 + 0.5)).collect();
    let steps = if closed { nu } else { nu - 1 } as f64;
    // (its two sides at each height, for one that is open: it may widen on its way down)
    let heights = |f: fn(f64, f64) -> f64, or: f64| at.iter().map(|a| a.1).fold(or, f);
    let (high, low) = (heights(f64::max, f64::NEG_INFINITY), heights(f64::min, f64::INFINITY));
    let row = |y: f64| ((high - y) / (high - low).max(1.0) * (nv - 1) as f64).clamp(0.0, (nv - 1) as f64);
    let mut sides: Vec<Option<(f64, f64)>> = (0..nv)
        .map(|j| {
            let mut s: Vec<f64> = at.iter().filter(|a| (row(a.1) - j as f64).abs() <= 0.75).map(|a| a.0).collect();
            (s.len() >= 4).then(|| (quantile(&mut s, 0.01), quantile(&mut s, 0.99)))
        })
        .collect();
    for j in 0..nv {
        if sides[j].is_none() {
            let near = (0..nv).filter(|&k| sides[k].is_some()).min_by_key(|&k| k.abs_diff(j))?;
            sides[j] = sides[near];
        }
    }
    let sides: Vec<(f64, f64)> = sides.into_iter().flatten().collect();
    let across = |s: f64, y: f64| {
        if closed {
            return s / (2.0 * PI) * steps;
        }
        let r = row(y);
        let (j, f) = (r as usize, r.fract());
        let (a, b) = (sides[j], sides[(j + 1).min(nv - 1)]);
        let (left, right) = (a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f);
        ((s - left) / (right - left).max(1e-3) * steps).clamp(0.0, steps)
    };
    // Each column's top and foot, where its cells are (a slanted hem is followed), a column without any between its neighbours'.
    let column = |u: f64| (u.round() as usize) % nu;
    let mut ends: Vec<Option<(f64, f64)>> = vec![None; nu];
    for (i, e) in ends.iter_mut().enumerate() {
        let mut y: Vec<f64> = at
            .iter()
            .filter(|a| {
                let d = (across(a.0, a.1) - i as f64).abs();
                d.min(if closed { nu as f64 - d } else { d }) <= 0.75
            })
            .map(|a| a.1)
            .collect();
        if y.len() >= 2 {
            *e = Some((quantile(&mut y, 0.99), quantile(&mut y, 0.01)));
        }
    }
    let known: Vec<usize> = (0..nu).filter(|&i| ends[i].is_some()).collect();
    let gone = |a: usize, b: usize| (a as i64 - b as i64).unsigned_abs() as usize;
    let end_of = |i: usize| -> (f64, f64) {
        let near = known.iter().min_by_key(|&&k| gone(k, i).min(if closed { nu - gone(k, i) } else { usize::MAX }));
        ends[i].or_else(|| ends[*near?]).unwrap_or((0.0, -1.0))
    };
    let ends: Vec<(f64, f64)> = (0..nu).map(end_of).collect();
    let between = |u: f64| -> (f64, f64) {
        let (i, f) = (u.floor() as usize, u.fract());
        let j = if closed { (i + 1) % nu } else { (i + 1).min(nu - 1) };
        let (a, b) = (ends[i % nu], ends[j]);
        (a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f)
    };
    let place = |a: f64, y: f64| -> (f64, f64) {
        let u = across(a, y);
        let (top, foot) = between(u);
        (u, (top - y) / (top - foot).max(1.0) * (nv - 1) as f64)
    };
    // The nodes: the middle of the cells around each one's place, a node without any from those around it.
    let mut sum = vec![([0.0f64; 3], 0.0f64); nu * nv];
    for ((c, _), &(a, y)) in cells.iter().zip(&at) {
        let (u, v) = place(a, y);
        let j = (v.round().max(0.0) as usize).min(nv - 1);
        let s = &mut sum[column(u) + nu * j];
        for k in 0..3 {
            s.0[k] += c[k] as f64 + 0.5;
        }
        s.1 += 1.0;
    }
    let mut nodes: Vec<Option<[f64; 3]>> = sum.iter().map(|(p, n)| (*n > 0.0).then(|| p.map(|v| v / n))).collect();
    while nodes.iter().any(Option::is_none) {
        let before = nodes.clone();
        for j in 0..nv {
            for i in 0..nu {
                if before[i + nu * j].is_some() {
                    continue;
                }
                let side = |di: i64, dj: i64| -> Option<[f64; 3]> {
                    let (a, b) = (i as i64 + di, j as i64 + dj);
                    let a = if closed { a.rem_euclid(nu as i64) } else { a };
                    ((0..nu as i64).contains(&a) && (0..nv as i64).contains(&b)).then(|| before[(a + nu as i64 * b) as usize]).flatten()
                };
                let near: Vec<[f64; 3]> = [(-1, 0), (1, 0), (0, -1), (0, 1)].iter().filter_map(|&(a, b)| side(a, b)).collect();
                if !near.is_empty() {
                    nodes[i + nu * j] = Some([0, 1, 2].map(|k| near.iter().map(|p| p[k]).sum::<f64>() / near.len() as f64));
                }
            }
        }
    }
    let nodes: Vec<[f64; 3]> = nodes.into_iter().flatten().collect();
    let node = |i: i64, j: i64| {
        let i = if closed { i.rem_euclid(nu as i64) } else { i.clamp(0, nu as i64 - 1) };
        nodes[(i + nu as i64 * j.clamp(0, nv as i64 - 1)) as usize]
    };
    let mut down = vec![0.0f64; nu * nv];
    let rested: Vec<Node> = (0..nu * nv)
        .map(|k| {
            let (i, j) = ((k % nu) as i64, (k / nu) as i64);
            let p = nodes[k];
            let out = unit(cross(sub(node(i + 1, j), node(i - 1, j)), sub(node(i, j + 1), node(i, j - 1))));
            let side = out[0] * (p[0] - axis[0]) + out[2] * (p[2] - axis[1]);
            if j > 0 {
                down[k] = down[k - nu] + len(sub(p, nodes[k - nu]));
            }
            Node { at: p, out: if side < 0.0 { out.map(|v| -v) } else { out }, down: down[k] }
        })
        .collect();
    // Its surface, each corner told by its place on the grid.
    let lo = g.cells.lo.map(|v| v - 1);
    let bounds = GridBox { dims: g.cells.dims.map(|v| v + 2) };
    let mut filled = vec![0u8; bounds.len()];
    for (c, colour) in &cells {
        if let Some(k) = bounds.at([c[0] - lo[0], c[1] - lo[1], c[2] - lo[2]]) {
            filled[k] = entries[*colour as usize];
        }
    }
    let part: Vec<u8> = filled.iter().map(|&c| u8::from(c != 0)).collect();
    let round = d.skin.clone().and_then(|s| s.data()).and_then(|s| s.round).unwrap_or(0.0);
    let mesh = Surface {
        bounds,
        cells: &filled,
        part: &part,
        shares: &|_| Shares::whole(0),
        group: &[0],
        parents: &[-1],
        // (its blocks of 2³ as its own box has them)
        lo: &[[1; 3]],
        smooth,
        round,
    }
    .mesh();
    let corners: Vec<ClothCorner> = mesh
        .corners
        .iter()
        .map(|c| {
            let p = [0, 1, 2].map(|k| c.at[k] as f64 / super::skin::CORNER_UNIT as f64 + lo[k] as f64);
            let (u, v) = place(along(p[0], p[2]), p[1]);
            ClothCorner { at: p.map(|v| v as f32), u: u as f32, v: v as f32, pad: [0.0; 3] }
        })
        .collect();
    let faces = mesh
        .faces
        .iter()
        .map(|f| {
            let c = [f.cell & 1023, f.cell >> 10 & 1023, f.cell >> 20];
            let corner = &corners[(f.corners[0] & 0xff_ffff) as usize];
            let out = rested[column(corner.u as f64) + nu * (corner.v.round().max(0.0) as usize).min(nv - 1)].out;
            let side = (f.corners[0] >> 24) as usize;
            let inward = out[side >> 1] * if side & 1 == 1 { 1.0 } else { -1.0 } < -0.3;
            // (its cells told from its own box's corner)
            SkinFace { cell: (c[0] - 1) | (c[1] - 1) << 10 | (c[2] - 1) << 20, look: f.look & !0xff00 | u32::from(inward) << 8, ..*f }
        })
        .collect();
    // (half its thickness: how far its cells are from the sheet between its nodes, out or in)
    let mut off: Vec<f64> = cells
        .iter()
        .zip(&at)
        .map(|((c, _), &(a, y))| {
            let (u, v) = place(a, y);
            let k = column(u) + nu * (v.round().max(0.0) as usize).min(nv - 1);
            dot(sub(c.map(|v| v as f64 + 0.5), rested[k].at), rested[k].out).abs()
        })
        .collect();
    let half = quantile(&mut off, 0.8).clamp(0.5, 2.0) + 0.5;
    // The limbs it rests on: those named, or the nearest, as many as there are capsules for.
    let reach = |c: &Capsule| {
        rested
            .iter()
            .map(|n| {
                let (d, r) = c.away(n.at);
                d - r
            })
            .fold(f64::INFINITY, f64::min)
    };
    let named: Option<FxHashSet<&str>> = g.cloth.collide.as_ref().map(|l| l.iter().map(String::as_str).collect());
    let length = rested.iter().map(|n| n.down).fold(0.0, f64::max);
    // (by default those under it, as it hangs: an arm held out at rest is not, whatever it comes to once down)
    let (clo, chi) = (g.cells.lo, [0, 1, 2].map(|a| g.cells.lo[a] + g.cells.dims[a]));
    let under = |c: &Capsule| {
        let inside = |p: [f64; 3], r: f64| (0..3).step_by(2).all(|a| p[a] + r > clo[a] as f64 - 10.0 && p[a] - r < chi[a] as f64 + 10.0);
        inside(c.a, c.ra) && inside(c.b, c.rb) && c.a[1].min(c.b[1]) < chi[1] as f64 && c.a[1].max(c.b[1]) > clo[1] as f64 - length
    };
    // (what is worn under it: what hangs there holds it off as a limb does, and its thickness is between it and the limbs)
    let below: Vec<&Garment> = d.garments.iter().filter(|o| !std::ptr::eq(*o, g) && *o != g && over(g, o, axis)).collect();
    let lined = if below.is_empty() { 0.0 } else { 4.0 };
    let mut held: Vec<Capsule> = below.iter().flat_map(|o| capsules_of_garment(o)).collect();
    held.truncate(MAX_CAPSULES / 2);
    let mut capsules: Vec<(f64, Capsule)> = (0..d.parts.len())
        .filter(|&p| named.as_ref().is_none_or(|l| l.contains(d.parts[p].name.as_str())))
        .flat_map(|p| capsules_of(d, p))
        .map(|c| (reach(&c), c))
        .filter(|c| named.is_some() || under(&c.1))
        .collect();
    capsules.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.part.cmp(&b.1.part)));
    let limbs = MAX_CAPSULES - held.len();
    let first = held.len();
    let capsules: Vec<Capsule> = held.into_iter().chain(capsules.into_iter().take(limbs).map(|c| c.1)).collect();
    let clear = rested
        .iter()
        .flat_map(|n| {
            capsules.iter().enumerate().map(|(k, c)| {
                let (d, r) = c.away(n.at);
                // (how far it is from the limb's side that it may keep; at its axis itself, nothing holds it off)
                ((r + half + GAP + if k < first { 0.0 } else { lined }).min(d) - r) as f32
            })
        })
        .collect();
    let sewn = sewn_to(d, g.pin, &(0..nu).map(|i| [rested[i].at[0], ends[i].0 + 1.0, rested[i].at[2]]).collect::<Vec<_>>());
    Some(ClothRest { grid: [nu, nv], closed, nodes: rested, capsules, clear, half, corners, faces, sewn, over: below.len() })
}

/// The shares of the skin nearest each of `tops`, just over a cloth's upper edge, among the cells that move with part `pin` and those that
/// it is joined to alone, of the edge's own height or above it (a model without a skin: that part's alone).
fn sewn_to(d: &ModelData, pin: usize, tops: &[[f64; 3]]) -> Vec<Shares> {
    const AWAY: i32 = 6;
    let skin = d.skin_cells();
    let joined = |p: usize| p == pin || d.parts[pin].parent == p as i32 || d.parts[p].parent == pin as i32;
    tops.iter()
        .map(|top| {
            let Some(skin) = &skin else { return Shares::whole(pin as u8) };
            let c = top.map(|v| v.floor() as i32);
            let mut best: Option<(i32, Shares)> = None;
            for z in -AWAY..=AWAY {
                for y in -1..=AWAY {
                    for x in -AWAY..=AWAY {
                        let far = x * x + y * y + z * z;
                        if far > AWAY * AWAY || best.as_ref().is_some_and(|b| b.0 <= far) {
                            continue;
                        }
                        let Some(k) = skin.bounds.at([c[0] + x, c[1] + y, c[2] + z]).filter(|&k| skin.part[k] > 0) else { continue };
                        let shares = skin.shares(k);
                        if shares.iter().all(|s| joined(s.0 as usize)) {
                            best = Some((far, shares));
                        }
                    }
                }
            }
            best.map_or(Shares::whole(pin as u8), |b| b.1)
        })
        .collect()
}
