//! The loose matter of a cut object: parts joined to nothing from the start, as the leaves a crown draws apart from their twigs, a pine's needles. The search from
//! a cut's sides (`tp_physics::parts::PartSearch`) goes from face to face and never meets them. Each belongs to the matter it is nearest to: it falls with the
//! branch it dresses, it stays where that stays. And it bears nothing: a bough sawn off whose twigs pass over such leaves was taken for lying on them, and hung in
//! the air (over a hundred parts of a pine cut in two).

use glam::IVec3;
use rustc_hash::{FxHashMap, FxHashSet};
use tp_physics::parts::{PartsMemo, joined, node_of, on_threads, split, volume_parts};
use tp_voxel::{BrickKey, SparseVolume};

/// A part of more than this many bricks' parts is no leaf: it is taken for matter that stands by itself.
const LOOSE_NODES: usize = 400;
/// How far (cells) what it belongs to is looked for, one cell in `STRIDE` each way.
const NEAR: i32 = 8;
const STRIDE: usize = 2;
/// Two sides of a cut a same leaf is this near to (cells) fall as one: a crown's branches, tangled, not a body each.
const GLUE: i32 = 4;

/// What a part of a cut object is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Of {
    /// Of this closed side of the cut.
    Side(u32),
    /// Of the side left open, or of matter of its own too large to be loose.
    Rest,
    Loose(u32),
}

pub(crate) struct LooseParts<'a> {
    v: &'a SparseVolume,
    of: FxHashMap<u64, Of>,
    pub parts: Vec<Vec<u64>>,
}

/// Where the parts of a brick go, by label.
type Row = Vec<Of>;

impl<'a> LooseParts<'a> {
    pub fn new(v: &'a SparseVolume, closed: &[Vec<u64>], open: impl Iterator<Item = u64>) -> Self {
        let mut of: FxHashMap<u64, Of> = open.map(|n| (n, Of::Rest)).collect();
        for (i, nodes) in closed.iter().enumerate() {
            of.extend(nodes.iter().map(|&n| (n, Of::Side(i as u32))));
        }
        Self { v, of, parts: Vec::new() }
    }

    /// What part `node` is, searched from it the first time.
    pub fn what(&mut self, node: u64, memo: &mut PartsMemo) -> Of {
        if let Some(&o) = self.of.get(&node) {
            return o;
        }
        let mut of = Of::Loose(self.parts.len() as u32);
        let mut nodes = vec![node];
        let mut met: FxHashSet<u64> = FxHashSet::default();
        met.insert(node);
        let mut at = 0;
        while at < nodes.len() && matches!(of, Of::Loose(_)) {
            let n = nodes[at];
            at += 1;
            joined(self.v, n, memo, |m| {
                if let Some(&known) = self.of.get(&m) {
                    of = known;
                } else if met.insert(m) {
                    nodes.push(m);
                }
            });
            if nodes.len() > LOOSE_NODES {
                of = Of::Rest;
            }
        }
        self.of.extend(nodes.iter().map(|&n| (n, of)));
        if matches!(of, Of::Loose(_)) {
            self.parts.push(nodes);
        }
        of
    }

    fn row(&mut self, key: BrickKey, memo: &mut PartsMemo) -> Row {
        let n = volume_parts(self.v, key, memo).map_or(0, |p| p.n as u16);
        (1..=n).map(|l| self.what(node_of(key, l), memo)).collect()
    }

    /// The loose parts nearer one of the sides that leave the object than what stays of it, added to that side's nodes. `leaves`: for each closed side, the place
    /// in `leaving` it leaves as, `None` when it stays. Returns the pairs of `leaving` that a same leaf holds together.
    pub fn go_with(&mut self, leaving: &mut [Vec<u64>], leaves: &[Option<usize>], memo: &mut PartsMemo) -> Vec<(usize, usize)> {
        let mut glued: Vec<(usize, usize)> = Vec::new();
        let mut seen: FxHashSet<u32> = FxHashSet::default();
        let mut decided: FxHashSet<u32> = FxHashSet::default();
        let mut rows: FxHashMap<u32, Row> = FxHashMap::default();
        let mut queue: Vec<(usize, IVec3)> = Vec::new();
        for (g, nodes) in leaving.iter().enumerate() {
            let mut last = u32::MAX;
            for &n in nodes {
                let key = split(n).0;
                if key.0 != last {
                    last = key.0;
                    queue.push((g, brick(key)));
                }
            }
        }
        // (by waves: the bricks about those of the last one, then what is loose in them, each looked at on any thread)
        while !queue.is_empty() {
            let mut met: Vec<(u32, usize)> = Vec::new();
            for (g, b) in queue.drain(..) {
                for i in 0..27 {
                    let Some(key) = key_of(b + IVec3::new(i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1)) else { continue };
                    if !seen.insert(key.0) {
                        continue;
                    }
                    let row = self.row(key, memo);
                    met.extend(row.iter().filter_map(|of| if let Of::Loose(k) = *of { decided.insert(k).then_some((k, g)) } else { None }));
                }
            }
            for &(k, _) in &met {
                for i in 0..self.parts[k as usize].len() {
                    let b = brick(split(self.parts[k as usize][i]).0);
                    for i in 0..27 {
                        let Some(key) = key_of(b + IVec3::new(i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1)) else { continue };
                        if !rows.contains_key(&key.0) {
                            let row = self.row(key, memo);
                            rows.insert(key.0, row);
                        }
                    }
                }
            }
            let to = on_threads(&met, 64, |&(k, _)| nearest(&self.parts[k as usize], leaves, &rows, memo));
            for ((k, g), to) in met.into_iter().zip(to) {
                // (near nothing but leaves: with those it was met from)
                let (to, with) = to.unwrap_or((Some(g), Vec::new()));
                let Some(to) = to else { continue };
                glued.extend(with.into_iter().map(|w| (to, w)));
                let nodes = &self.parts[k as usize];
                leaving[to].extend_from_slice(nodes);
                queue.extend(nodes.iter().map(|&n| (to, brick(split(n).0))));
            }
        }
        glued
    }
}

/// Which of the sides that leave a loose part (`nodes`) is the nearest to, `Some((None, _))` when it is what stays, `None` when nothing is within `NEAR` cells of
/// it; and the other sides that leave it touches almost too. `rows` and `memo`: of every brick about its own.
fn nearest(nodes: &[u64], leaves: &[Option<usize>], rows: &FxHashMap<u32, Row>, memo: &PartsMemo) -> Option<(Option<usize>, Vec<usize>)> {
    let parts = |key: BrickKey| memo.get(&key.0).and_then(|p| p.as_ref());
    let (mut lo, mut hi) = (IVec3::splat(i32::MAX), IVec3::splat(i32::MIN));
    for &n in nodes {
        let (key, label) = split(n);
        let Some(p) = parts(key) else { continue };
        let at = brick(key) * 16;
        for (i, _) in p.labels.iter().enumerate().filter(|(_, l)| **l == label) {
            let c = at + IVec3::new((i & 15) as i32, (i >> 4 & 15) as i32, (i >> 8) as i32);
            lo = lo.min(c);
            hi = hi.max(c);
        }
    }
    let far = NEAR * NEAR + 1;
    let mut stays = far;
    let mut near: Vec<(usize, i32)> = Vec::new();
    let (from, to) = ((lo - NEAR).max(IVec3::ZERO), hi + NEAR);
    for bz in from.z >> 4..=to.z >> 4 {
        for by in from.y >> 4..=to.y >> 4 {
            for bx in from.x >> 4..=to.x >> 4 {
                let Some(key) = key_of(IVec3::new(bx, by, bz)) else { continue };
                let (Some(p), Some(row)) = (parts(key), rows.get(&key.0)) else { continue };
                if row.iter().all(|o| matches!(o, Of::Loose(_))) {
                    continue;
                }
                let at = IVec3::new(bx, by, bz) * 16;
                let (a, b) = ((from - at).max(IVec3::ZERO), (to - at).min(IVec3::splat(15)));
                for z in (a.z..=b.z).step_by(STRIDE) {
                    for y in (a.y..=b.y).step_by(STRIDE) {
                        for x in (a.x..=b.x).step_by(STRIDE) {
                            let l = p.labels[(x + 16 * y + 256 * z) as usize];
                            if l == 0 {
                                continue;
                            }
                            let side = match row[l as usize - 1] {
                                Of::Loose(_) => continue,
                                Of::Side(i) => leaves[i as usize],
                                Of::Rest => None,
                            };
                            let c = at + IVec3::new(x, y, z);
                            let d = (lo - c).max(c - hi).max(IVec3::ZERO);
                            let d = d.dot(d);
                            match side {
                                None => stays = stays.min(d),
                                Some(g) => match near.iter_mut().find(|e| e.0 == g) {
                                    Some(e) => e.1 = e.1.min(d),
                                    None => near.push((g, d)),
                                },
                            }
                        }
                    }
                }
            }
        }
    }
    match near.iter().copied().filter(|e| e.1 < far).min_by_key(|e| (e.1, e.0)) {
        None => (stays < far).then_some((None, Vec::new())),
        Some((_, d)) if stays < d => Some((None, Vec::new())),
        Some((g, _)) => {
            let with = near.iter().filter(|e| e.0 != g && e.1 <= GLUE * GLUE && e.1 <= stays).map(|e| e.0).collect();
            Some((Some(g), with))
        }
    }
}

fn brick(key: BrickKey) -> IVec3 {
    IVec3::from_array(key.coords().map(|c| c as i32))
}

fn key_of(b: IVec3) -> Option<BrickKey> {
    (b.min_element() >= 0 && b.max_element() < 1024).then(|| BrickKey::new(b.x as u32, b.y as u32, b.z as u32))
}
