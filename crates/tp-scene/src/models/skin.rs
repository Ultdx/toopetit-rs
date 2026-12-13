//! A model's skin (`skin`, `docs/architecture/characters.md`): the share each rigid part has in the place of each cell, so that the surface
//! drawn bends over a joint instead of opening there. The parts stay as they are, for the physics, the cuts, the queries and the shadows;
//! only what the eye sees bends (`tp_render::skins`).
//!
//! The shares come from the model's own skin weights where a file has some (`JOINTS_0`, `WEIGHTS_0`, an FBX's clusters: `voxelize.rs` averages
//! them over each surface cell, the cells inside take the nearest's), else from its shape: across each joint, over the limb's radius on either
//! side of the cut, measured through the matter (an arm along the body shares nothing with it there).

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use super::cells::{GridBox, ModelGrid, SIDES, each_cell};
use super::joints::{Cut, cuts};
use super::{ModelData, base64, to_base64};
use crate::error::SceneError;

/// A model's skin: `true`, or how it bends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SkinOption {
    On(bool),
    With(SkinData),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkinData {
    /// How far its corners are rounded: 0, the faces of its cells (the voxels' look), to 1, a smooth surface through them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub round: Option<f64>,
    /// How far from a joint it bends, of the limb's radius (1 by default), where the shares come from its shape.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend: Option<f64>,
    /// The shares of its cells, in base64 ([`encode`]); none: from its shape.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<String>,
    /// The cells not in `weights` move as the nearest that is (a mesh's: its surface alone is listed), else as their own part does.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub near: bool,
}

impl SkinData {
    pub fn plain() -> Self {
        Self { round: None, blend: None, weights: None, near: false }
    }
}

impl SkinOption {
    /// What a scene asks (`self`) of what the model's file says.
    pub fn over(&self, file: Option<SkinOption>) -> Option<SkinData> {
        let file = file.and_then(|f| f.data());
        match self {
            SkinOption::On(false) => None,
            SkinOption::On(true) => Some(file.unwrap_or_else(SkinData::plain)),
            SkinOption::With(s) => {
                let f = file.unwrap_or_else(SkinData::plain);
                let own = s.weights.is_some();
                Some(SkinData {
                    round: s.round.or(f.round),
                    blend: s.blend.or(f.blend),
                    near: if own { s.near } else { f.near },
                    weights: if own { s.weights.clone() } else { f.weights },
                })
            }
        }
    }
    pub fn data(self) -> Option<SkinData> {
        match self {
            SkinOption::On(false) => None,
            SkinOption::On(true) => Some(SkinData::plain()),
            SkinOption::With(s) => Some(s),
        }
    }
}

/// Up to four shares: indices (bones in a file, parts once read) and their weights of 255, the greatest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Shares {
    pub of: [u8; 4],
    pub weight: [u8; 4],
}

impl Shares {
    pub fn whole(of: u8) -> Self {
        Self { of: [of, 0, 0, 0], weight: [255, 0, 0, 0] }
    }

    /// The four greatest of `list` (an index given twice counted once, its weights added), their weights made 255 in all.
    pub fn of(list: &mut Vec<(u8, f64)>) -> Option<Self> {
        list.retain(|s| s.1 > 0.0);
        list.sort_by_key(|s| s.0);
        list.dedup_by(|b, a| {
            let same = a.0 == b.0;
            if same {
                a.1 += b.1;
            }
            same
        });
        list.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        list.truncate(4);
        let sum: f64 = list.iter().map(|s| s.1).sum();
        if sum <= 0.0 {
            return None;
        }
        let mut out = Self::default();
        let mut left = 255i32;
        for (k, s) in list.iter().enumerate().skip(1) {
            let w = (s.1 / sum * 255.0).round() as i32;
            (out.of[k], out.weight[k]) = (if w > 0 { s.0 } else { 0 }, w as u8);
            left -= w;
        }
        (out.of[0], out.weight[0]) = (list[0].0, left as u8);
        Some(out)
    }

    pub fn iter(&self) -> impl Iterator<Item = (u8, u8)> + '_ {
        (0..4).filter(|&k| self.weight[k] > 0).map(|k| (self.of[k], self.weight[k]))
    }

    /// What two cells have in common, of 255: two on either side of a joint move nearly as one, two thighs that touch have nothing.
    pub fn common(&self, o: &Shares) -> u32 {
        self.iter().map(|(p, w)| w.min(o.weight_of(p)) as u32).sum()
    }

    /// The weight of `of` (0: none).
    pub fn weight_of(&self, of: u8) -> u8 {
        self.iter().find(|s| s.0 == of).map_or(0, |s| s.1)
    }
}

/// The shares of cells `list` (their index in the model's box, in order), written: for each, how far it is from the one before (LEB128; the
/// first from the box's start), how many shares it has, then each one's bone and weight of 255, a byte each.
pub fn encode(list: &[(u32, Shares)]) -> String {
    let mut out = Vec::with_capacity(list.len() * 5);
    let mut at = 0;
    for &(k, s) in list {
        let mut d = k - at;
        at = k;
        loop {
            let b = (d & 127) as u8;
            d >>= 7;
            out.push(if d > 0 { b | 128 } else { b });
            if d == 0 {
                break;
            }
        }
        out.push(s.iter().count() as u8);
        for (of, w) in s.iter() {
            out.extend([of, w]);
        }
    }
    to_base64(&out)
}

/// [`encode`] read back; none when the text is cut or not of this form.
pub fn decode(text: &str) -> Option<Vec<(u32, Shares)>> {
    let bytes = base64(text);
    let mut b = bytes.iter().copied();
    let mut out = Vec::new();
    let mut at = 0u32;
    while let Some(first) = b.next() {
        let (mut d, mut shift, mut v) = (0u32, 0, first);
        loop {
            d |= ((v & 127) as u32).checked_shl(shift)?;
            if v & 128 == 0 {
                break;
            }
            shift += 7;
            v = b.next()?;
        }
        at = at.checked_add(d)?;
        let n = b.next()?;
        if !(1..=4).contains(&n) {
            return None;
        }
        let mut s = Shares::default();
        for k in 0..n as usize {
            (s.of[k], s.weight[k]) = (b.next()?, b.next()?);
        }
        out.push((at, s));
    }
    Some(out)
}

/// A model's cells as its skin has them: each one's colour, the part it is drawn as (+ 1; 0: no cell) and, where it does not move with that part
/// alone, its shares by part.
#[derive(Debug, Clone, PartialEq)]
pub struct SkinCells {
    pub bounds: GridBox,
    pub cells: Vec<u8>,
    pub part: Vec<u8>,
    shared: Lot,
}

impl SkinCells {
    /// The shares of cell `k` by part.
    #[inline]
    pub fn shares(&self, k: usize) -> Shares {
        self.shared.get(k).unwrap_or_else(|| Shares::whole(self.part[k].saturating_sub(1)))
    }
    /// How many cells move with more than one part.
    pub fn blended(&self) -> usize {
        self.shared.list.iter().filter(|s| s.1.weight[1] > 0).count()
    }
}

/// The shares of some cells of a box: each cell's place in the list, + 1 (a cell's are asked for a million times as a surface is made: an array, not
/// a table).
#[derive(Debug, Clone, PartialEq)]
struct Lot {
    place: Vec<u32>,
    list: Vec<(u32, Shares)>,
}

impl Lot {
    fn new(cells: usize) -> Self {
        Self { place: vec![0; cells], list: Vec::new() }
    }
    #[inline]
    fn get(&self, k: usize) -> Option<Shares> {
        match self.place[k] {
            0 => None,
            p => Some(self.list[p as usize - 1].1),
        }
    }
    fn set(&mut self, k: u32, s: Shares) {
        match self.place[k as usize] {
            0 => {
                self.list.push((k, s));
                self.place[k as usize] = self.list.len() as u32;
            }
            p => self.list[p as usize - 1].1 = s,
        }
    }
    /// Only those that `keep`, in the cells' order.
    fn kept(self, keep: impl Fn(u32, &Shares) -> bool) -> Self {
        let mut out = Self { place: self.place, list: self.list };
        for (k, _) in &out.list {
            out.place[*k as usize] = 0;
        }
        out.list.retain(|(k, s)| keep(*k, s));
        out.list.sort_unstable_by_key(|l| l.0);
        for (i, (k, _)) in out.list.iter().enumerate() {
            out.place[*k as usize] = i as u32 + 1;
        }
        out
    }
}

/// The part that moves as each bone does: its own, else the nearest ancestor's that has one (a finger's bone: its hand's), else the first.
fn part_of_bones(d: &ModelData) -> Vec<u8> {
    let Some(s) = d.skeleton.as_ref() else { return Vec::new() };
    (0..s.bones.len())
        .map(|b| {
            let mut b = b as i32;
            // (bounded: a file's parents may go round)
            for _ in 0..=s.bones.len() {
                if let Some(p) = d.parts.iter().position(|p| p.bone == b) {
                    return p as u8;
                }
                b = s.bones.get(b as usize).map_or(-1, |x| x.parent);
                if b < 0 {
                    break;
                }
            }
            0
        })
        .collect()
}

/// A model's skin read: its shares given (`skin.weights`) or worked out from its shape; none for a model of one part or without a skeleton.
pub fn read(d: &ModelData, skin: &SkinData) -> Result<Option<SkinCells>, SceneError> {
    if d.skeleton.is_none() || d.parts.len() < 2 {
        return Ok(None);
    }
    let Some(g) = ModelGrid::of(d) else {
        return Err(SceneError::validation("skin: a model of 254 parts at most"));
    };
    let shared = match &skin.weights {
        None => from_shape(d, &g, &cuts(d, &g), skin.blend.unwrap_or(1.0)),
        Some(text) => {
            let bones = part_of_bones(d);
            let list = decode(text).ok_or_else(|| SceneError::validation("skin: its weights cannot be read"))?;
            let mut shared = Lot::new(g.part.len());
            let mut shares = Vec::new();
            for (k, s) in list {
                if g.part.get(k as usize).is_none_or(|&p| p == 0) {
                    continue;
                }
                shares.clear();
                shares.extend(s.iter().map(|(b, w)| (bones.get(b as usize).copied().unwrap_or(0), w as f64)));
                if let Some(s) = Shares::of(&mut shares) {
                    shared.set(k, s);
                }
            }
            if skin.near {
                spread(&g, &mut shared);
            }
            shared
        }
    };
    let ModelGrid { bounds, cells, mut part } = g;
    // (a cell two parts hold, their joint overlapped: drawn as the one that moves it most)
    for p in 0..d.parts.len() {
        each_cell(d, p, |c, _| {
            let Some(k) = bounds.at(c).filter(|&k| part[k] != p as u8 + 1) else { return };
            if let Some(s) = shared.get(k) {
                if s.weight_of(p as u8) > s.weight_of(part[k] - 1) {
                    part[k] = p as u8 + 1;
                }
            }
        });
    }
    let shared = shared.kept(|k, s| *s != Shares::whole(part[k as usize] - 1));
    Ok(Some(SkinCells { bounds, cells, part, shared }))
}

/// The cells without shares given those of the nearest that has some, through the matter.
fn spread(g: &ModelGrid, shared: &mut Lot) {
    // (the list is the queue: those given some are read in turn after those that had some, in the cells' order)
    let mut i = 0;
    while let Some(&(k, s)) = shared.list.get(i) {
        for j in g.bounds.around(k as usize) {
            if g.part[j] != 0 && shared.place[j] == 0 {
                shared.set(j as u32, s);
            }
        }
        i += 1;
    }
}

/// How far each cell is from cells `from` (their indices), through the matter, up to `most` cells; from a part to its parent or its child alone (an
/// arm along the body is far from it, though it touches it). `near`: the box's cells, all `u32::MAX`, left so.
fn away(d: &ModelData, g: &ModelGrid, from: &[u32], most: f64, near: &mut [u32]) -> Vec<(u32, f64)> {
    let far2 = |a: usize, b: usize| {
        let (p, q) = (g.bounds.cell(a), g.bounds.cell(b));
        (0..3).map(|i| (p[i] - q[i]).pow(2)).sum::<i32>()
    };
    let most2 = (most * most) as i32;
    // (each cell: the nearest of them found so far, passed on to its neighbours when it is nearer than theirs)
    let mut met: Vec<u32> = Vec::with_capacity(8 * from.len());
    for &k in from {
        if near[k as usize] == u32::MAX {
            near[k as usize] = k;
            met.push(k);
        }
    }
    let mut queue: std::collections::VecDeque<u32> = met.iter().copied().collect();
    while let Some(k) = queue.pop_front() {
        let source = near[k as usize] as usize;
        let me = g.part[k as usize] as usize - 1;
        for j in g.bounds.around(k as usize) {
            let Some(p) = (g.part[j] as usize).checked_sub(1) else { continue };
            if p != me && d.parts[p].parent != me as i32 && d.parts[me].parent != p as i32 {
                continue;
            }
            let was = near[j];
            let away = far2(source, j);
            if away <= most2 && (was == u32::MAX || away < far2(was as usize, j)) {
                if was == u32::MAX {
                    met.push(j as u32);
                }
                near[j] = source as u32;
                queue.push_back(j as u32);
            }
        }
    }
    met.into_iter().map(|k| (k, (far2(std::mem::replace(&mut near[k as usize], u32::MAX) as usize, k as usize) as f64).sqrt())).collect()
}

/// The shares of the cells around each joint. A joint parts what it carries (its child and all after it) from the rest; a cell is carried by it from 0
/// to 1 over the limb's radius (times `blend`) on each side of its cut, and a part's share is what its joint carries less what those after it do:
/// the same from one part to the next, however near their joints are (a spine's). Those within a joint's reach are listed even where they move with
/// one part alone (held by both parts once overlapped, they then still say whose they are).
fn from_shape(d: &ModelData, g: &ModelGrid, cuts: &[Cut], blend: f64) -> Lot {
    let n = d.parts.len();
    // (after[c * n + p]: p is c or comes after it)
    let mut after = vec![false; n * n];
    for p in 0..n {
        let mut c = p as i32;
        for _ in 0..=n {
            after[c as usize * n + p] = true;
            c = d.parts[c as usize].parent;
            if c < 0 {
                break;
            }
        }
    }
    // (each cell near a joint and what that joint carries of it: in a list, then by cell)
    let mut carried: Vec<(u32, u8, f64)> = Vec::new();
    let mut near = vec![u32::MAX; g.part.len()];
    for c in cuts {
        let wide = (c.limb.min(c.reach) * blend.clamp(0.0, 4.0)).max(1.0);
        let most = wide.max(c.reach + 2.0);
        let cells: Vec<u32> = c.of_child.iter().chain(&c.of_parent).chain(&c.over).copied().collect();
        for (k, away) in away(d, g, &cells, most, &mut near) {
            let beyond = after[c.child * n + g.part[k as usize] as usize - 1];
            let t = (0.5 + if beyond { away + 0.5 } else { -away - 0.5 } / (2.0 * wide)).clamp(0.0, 1.0);
            carried.push((k, c.child as u8, t * t * (3.0 - 2.0 * t)));
        }
    }
    let mut by = vec![0.0f64; n];
    let mut taken = vec![0.0f64; n];
    let mut list: Vec<(u8, f64)> = Vec::with_capacity(n);
    let mut out = Lot::new(g.part.len());
    carried.sort_unstable_by_key(|c| (c.0, c.1));
    for joints in carried.chunk_by(|a, b| a.0 == b.0) {
        let k = joints[0].0;
        let me = g.part[k as usize] as usize - 1;
        for p in 0..n {
            by[p] = f64::from(after[p * n + me]);
        }
        for &(_, c, share) in joints {
            by[c as usize] = share;
        }
        // (no more carried by a joint than by the one before it, nor by those after it together than by it; parents first)
        taken.fill(0.0);
        for p in 0..n {
            if let Ok(q) = usize::try_from(d.parts[p].parent) {
                by[p] = by[p].min(by[q] - taken[q]).max(0.0);
                taken[q] += by[p];
            }
        }
        list.clear();
        list.extend((0..n).map(|p| (p as u8, by[p] - taken[p])).filter(|s| s.1 > 1e-3));
        if let Some(s) = Shares::of(&mut list) {
            out.set(k, s);
        }
    }
    out
}

/// The shares read (`cells`) as a file keeps them: each listed cell's, by bone.
pub fn write(d: &ModelData, cells: &SkinCells) -> String {
    let bone = |p: u8| d.parts.get(p as usize).map_or(0, |p| p.bone.max(0) as u8);
    let mut list: Vec<(u32, Shares)> = cells.shared.list.iter().map(|&(k, s)| (k, Shares { of: s.of.map(bone), ..s })).collect();
    // (a cell that moves with the part it is drawn as, held by another too)
    for p in 0..d.parts.len() {
        each_cell(d, p, |c, _| {
            if let Some(k) = cells.bounds.at(c).filter(|&k| cells.part[k] != p as u8 + 1 && cells.shared.place[k] == 0) {
                list.push((k as u32, Shares::whole(bone(cells.part[k] - 1))));
            }
        });
    }
    list.sort_by_key(|l| l.0);
    list.dedup_by_key(|l| l.0);
    encode(&list)
}

// ---- the surface

/// A corner of the surface: where it is at rest (32nds of a cell, in the model's box) and its shares by part.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkinCorner {
    pub at: [i16; 4],
    pub of: [u8; 4],
    pub weight: [u8; 4],
}

/// A face of a cell on the surface: its four corners (the side it looks to in the first one's high byte: -x, +x, -y, +y, -z, +z), its cell
/// (10 bits an axis), then its matter, its part and the stored normal of its cell (octahedral, 0: the face's own).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkinFace {
    pub corners: [u32; 4],
    pub cell: u32,
    pub look: u32,
}

/// The 32nds of a cell a corner's place is given in.
pub const CORNER_UNIT: f32 = 32.0;

/// Two cells that touch move together when they have this much in common (of 255); else the surface passes between them.
const TOGETHER: u32 = 64;

/// A model's surface: its cells' faces on the air, each corner one for every face around it (no crack can open between two). Two cells that touch
/// at rest and do not move together (a thigh on the other, an arm along the body) have each their own.
#[derive(Debug, Clone, Default)]
pub struct SkinMesh {
    pub corners: Vec<SkinCorner>,
    pub faces: Vec<SkinFace>,
}

/// What the surface is made of: the cells of a box (0: air), and what is known of each.
pub struct Surface<'a> {
    pub bounds: GridBox,
    /// Each cell's entry of the world's palette.
    pub cells: &'a [u8],
    /// The part each is drawn as, + 1.
    pub part: &'a [u8],
    pub shares: &'a dyn Fn(usize) -> Shares,
    /// Each part's group: parts cut from each other share no corner, and the faces between them are drawn.
    pub group: &'a [u8],
    /// Each part's parent (-1: none).
    pub parents: &'a [i32],
    /// Each part's corner in the box (a cell's normals are told by blocks of 2³ of its part, as a rigid object's are).
    pub lo: &'a [[i32; 3]],
    /// Whether a matter is drawn with its stored normal (else its faces are flat).
    pub smooth: &'a dyn Fn(u8) -> bool,
    pub round: f64,
}

/// The corners of the face looking to side `s` of a cell, as it is drawn (counter-clockwise from outside, y up, right-handed).
const FACE: [[[i32; 3]; 4]; 6] = [
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
    [[1, 0, 1], [1, 0, 0], [1, 1, 0], [1, 1, 1]],
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
    [[0, 1, 1], [1, 1, 1], [1, 1, 0], [0, 1, 0]],
    [[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]],
    [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
];

impl Surface<'_> {
    /// The cell at `c`, if there is one: its index and its part.
    #[inline]
    fn cell(&self, c: [i32; 3]) -> Option<(usize, u8)> {
        let k = self.bounds.at(c)?;
        (self.cells[k] != 0 && self.part[k] != 0).then(|| (k, self.part[k] - 1))
    }

    /// Whether two cells, with their parts, move together.
    fn together(&self, a: (usize, u8), b: (usize, u8)) -> bool {
        self.group[a.1 as usize] == self.group[b.1 as usize] && (self.shares)(a.0).common(&(self.shares)(b.0)) >= TOGETHER
    }

    pub fn mesh(&self) -> SkinMesh {
        let b = self.bounds;
        let mut out = SkinMesh::default();
        // (each corner of the box the surface passes by: for the eight cells around it, the corner drawn for each)
        let mut corner_of: FxHashMap<u32, [u32; 8]> = FxHashMap::default();
        // (per corner: the middle of the faces around it, their number)
        let mut middles: Vec<([f64; 3], f64)> = Vec::new();
        let mut normals: FxHashMap<(u8, [i32; 3]), u16> = FxHashMap::default();
        let [cx, cy] = [b.dims[0] + 1, b.dims[1] + 1];
        for k in 0..b.len() {
            if self.cells[k] == 0 || self.part[k] == 0 {
                continue;
            }
            let c = b.cell(k);
            let me = (k, self.part[k] - 1);
            let part = me.1;
            for (s, side) in SIDES.iter().enumerate() {
                if self.cell([c[0] + side[0], c[1] + side[1], c[2] + side[2]]).is_some_and(|o| self.together(me, o)) {
                    continue;
                }
                let middle = [0, 1, 2].map(|a| c[a] as f64 + 0.5 + 0.5 * side[a] as f64);
                let mut face = SkinFace { cell: c[0] as u32 | (c[1] as u32) << 10 | (c[2] as u32) << 20, ..Default::default() };
                for (i, o) in FACE[s].iter().enumerate() {
                    let q = [c[0] + o[0], c[1] + o[1], c[2] + o[2]];
                    let around = corner_of.entry((q[0] + cx * (q[1] + cy * q[2])) as u32).or_insert_with(|| {
                        let around = self.corners_at(q, &mut out.corners);
                        middles.resize(out.corners.len(), ([0.0; 3], 0.0));
                        around
                    });
                    // (this cell's place among the eight: o is 1 where the corner is on its far side, the cell then the lower one)
                    let at = around[(o[0] | o[1] << 1 | o[2] << 2) as usize];
                    face.corners[i] = at;
                    let m = &mut middles[at as usize];
                    for a in 0..3 {
                        m.0[a] += middle[a];
                    }
                    m.1 += 1.0;
                }
                face.corners[0] |= (s as u32) << 24;
                let matter = self.cells[k];
                let normal = if (self.smooth)(matter) || self.round > 0.0 {
                    let lo = self.lo[part as usize];
                    let block = [0, 1, 2].map(|a| (c[a] - lo[a]).div_euclid(2));
                    *normals.entry((part, block)).or_insert_with(|| self.block_normal(part, block))
                } else {
                    0
                };
                face.look = matter as u32 | (part as u32) << 8 | (normal as u32) << 16;
                out.faces.push(face);
            }
        }
        if self.round > 0.0 {
            let r = self.round.min(1.0);
            for (c, (sum, n)) in out.corners.iter_mut().zip(&middles) {
                for a in 0..3 {
                    let at = c.at[a] as f64 / CORNER_UNIT as f64;
                    c.at[a] = ((at + (sum[a] / n - at) * r) * CORNER_UNIT as f64).round() as i16;
                }
            }
        }
        out
    }

    /// The corners drawn at point `q` of the box: one for each lot of the cells around it that move together, its shares all of theirs. For each
    /// of the eight cells, the one it has.
    fn corners_at(&self, q: [i32; 3], corners: &mut Vec<SkinCorner>) -> [u32; 8] {
        let cells: [Option<(usize, u8)>; 8] = std::array::from_fn(|i| {
            let i = i as i32;
            self.cell([q[0] - (i & 1), q[1] - (i >> 1 & 1), q[2] - (i >> 2)])
        });
        let mut out = [u32::MAX; 8];
        for i in 0..8 {
            if cells[i].is_none() || out[i] != u32::MAX {
                continue;
            }
            let at = corners.len() as u32;
            let mut lot = vec![i];
            out[i] = at;
            let mut n = 0;
            let mut list: Vec<(u8, f64)> = Vec::with_capacity(16);
            while let Some(a) = lot.get(n).and_then(|&j| cells[j]) {
                n += 1;
                let group = self.group[a.1 as usize];
                let before = list.len();
                list.extend((self.shares)(a.0).iter().filter(|s| self.group[s.0 as usize] == group).map(|(p, w)| (p, w as f64)));
                // (all its shares cut away from it: its own part's)
                if list.len() == before {
                    list.push((a.1, 1.0));
                }
                for (j, b) in cells.iter().enumerate() {
                    if out[j] == u32::MAX && b.is_some_and(|b| self.together(a, b)) {
                        out[j] = at;
                        lot.push(j);
                    }
                }
            }
            let s = Shares::of(&mut list).unwrap_or_default();
            corners.push(SkinCorner { at: [q[0], q[1], q[2], 0].map(|v| (v as f32 * CORNER_UNIT) as i16), of: s.of, weight: s.weight });
        }
        out
    }

    /// The stored normal of a block of 2³ cells of a part (`tp_voxel::brick_normals`'s, over the whole model: no cut seen at the joints).
    fn block_normal(&self, part: u8, block: [i32; 3]) -> u16 {
        let lo = self.lo[part as usize];
        let group = self.group[part as usize];
        // (as it is seen: of the cells around, those that move with it)
        let near = |a: u8, b: u8| a == b || self.parents[a as usize] == b as i32 || self.parents[b as usize] == a as i32;
        let solid = |c: [i32; 3]| self.cell(c).is_some_and(|o| self.group[o.1 as usize] == group && near(o.1, part));
        let mut sum = [0.0f32; 3];
        for i in 0..8 {
            let c = [0, 1, 2].map(|a| lo[a] + 2 * block[a] + (i >> a & 1));
            if !solid(c) || SIDES.iter().all(|s| solid([c[0] + s[0], c[1] + s[1], c[2] + s[2]])) {
                continue;
            }
            let mut g = [0.0f64; 3];
            for n in 0..27 {
                let d = [n % 3 - 1, n / 3 % 3 - 1, n / 9 - 1];
                if d == [0; 3] || !solid([c[0] + d[0], c[1] + d[1], c[2] + d[2]]) {
                    continue;
                }
                let l = d.iter().map(|v| v * v).sum::<i32>() as f64;
                for a in 0..3 {
                    g[a] -= d[a] as f64 / l;
                }
            }
            let l = g.iter().map(|v| v * v).sum::<f64>().sqrt();
            if l >= 1e-6 {
                for a in 0..3 {
                    sum[a] += (g[a] / l) as f32;
                }
            }
        }
        let [a, b] = tp_voxel::encode_normal(sum[0], sum[1], sum[2]);
        a as u16 | (b as u16) << 8
    }
}
