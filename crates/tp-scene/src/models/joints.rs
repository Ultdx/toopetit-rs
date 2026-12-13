//! The joints of a model cut in rigid parts (`docs/architecture/characters.md`): where two parts meet, and `joints: "overlap"`, which gives
//! both the cells around their pivot. A limb's cut is a disc; turned about its pivot, two discs open a wedge on the outside of the bend, dark
//! inside. What lies within the limb's radius of the pivot is a ball: turned about its centre it fills the same place, so the two balls the
//! parts share close the wedge whatever the angle. No wider than the matter around the pivot: at a hip or a shoulder, where the limb's root is
//! wide and its pivot near the skin, a ball cut by the body's side would turn out of it. Nothing is drawn differently at rest: no cell is
//! made, only held twice.

use rustc_hash::{FxHashMap, FxHashSet};

use super::ModelData;
use super::cells::{ModelGrid, each_cell, pack_part, pivots};

/// Where a part meets its parent.
#[derive(Debug, Clone)]
pub struct Cut {
    pub child: usize,
    pub parent: usize,
    /// The joint, in the cells of the model's box: the bone's head, or the middle of the cut for a part without one.
    pub pivot: [f64; 3],
    /// The cells of each side that touch the other (indices in the model's box).
    pub of_child: Vec<u32>,
    pub of_parent: Vec<u32>,
    /// The cells on either side that meet there without their parts being each other's parent (a thin vertebra passed over): what the joint carries
    /// against what it does not, within its reach.
    pub over: Vec<u32>,
    /// The radius of a disc of the cut's area, and how far from the pivot its rim is (cells).
    pub limb: f64,
    pub reach: f64,
    /// The radius of the largest ball around the pivot with no air in it (cells, at most `reach`).
    pub within: f64,
}

/// The centre of cell `c`, its distance from `p` squared (cells).
fn d2(c: [i32; 3], p: [f64; 3]) -> f64 {
    (0..3).map(|a| (c[a] as f64 + 0.5 - p[a]).powi(2)).sum()
}

/// Where each part of a model meets its parent: the cells in contact around the pivot (an arm resting along the body touches it elsewhere too:
/// left out), none for a root or a part that does not touch its parent.
pub fn cuts(d: &ModelData, g: &ModelGrid) -> Vec<Cut> {
    let n = d.parts.len();
    let pivots = pivots(d);
    let mut sides: Vec<(Vec<u32>, Vec<u32>)> = vec![Default::default(); n];
    // (two cells that touch and whose parts are neither each other's parent: the first's, and the joints between the two)
    let mut over: Vec<(u32, Vec<usize>)> = Vec::new();
    let up = |p: usize| usize::try_from(d.parts[p].parent).ok();
    let between = |a: usize, b: usize| -> Vec<usize> {
        // (each one's line up to the root, what they share left out: the joints of the way from one to the other)
        let line = |mut p: usize| {
            let mut l = vec![p];
            while let Some(q) = up(p).filter(|_| l.len() <= n) {
                l.push(q);
                p = q;
            }
            l
        };
        let (a, b) = (line(a), line(b));
        a.iter().filter(|p| !b.contains(p)).chain(b.iter().filter(|p| !a.contains(p))).copied().collect()
    };
    let mut ways: FxHashMap<(usize, usize), Vec<usize>> = FxHashMap::default();
    for k in 0..g.part.len() {
        if g.part[k] == 0 {
            continue;
        }
        let me = g.part[k] as usize - 1;
        let mut seen = [usize::MAX; 6];
        for (i, j) in g.bounds.around(k).enumerate() {
            if g.part[j] == 0 {
                continue;
            }
            let other = g.part[j] as usize - 1;
            if other == me || seen.contains(&other) {
                continue;
            }
            seen[i] = other;
            if d.parts[me].parent == other as i32 {
                sides[me].0.push(k as u32);
            } else if d.parts[other].parent == me as i32 {
                sides[other].1.push(k as u32);
            } else {
                let way = ways.entry((me, other)).or_insert_with(|| between(me, other));
                if way.len() <= 3 {
                    over.push((k as u32, way.clone()));
                }
            }
        }
    }
    let mut out = Vec::new();
    for (child, (of_child, of_parent)) in sides.into_iter().enumerate() {
        if of_child.is_empty() || of_parent.is_empty() {
            continue;
        }
        let at = |k: &u32| g.bounds.cell(*k as usize);
        let pivot = pivots[child].unwrap_or_else(|| {
            let mut m = [0.0; 3];
            for c in of_child.iter().map(at) {
                for a in 0..3 {
                    m[a] += (c[a] as f64 + 0.5) / of_child.len() as f64;
                }
            }
            m
        });
        let of_child = patch(g, &of_child, pivot);
        // (the parent's side of that patch alone)
        let mine: FxHashSet<u32> = of_child.iter().copied().collect();
        let of_parent: Vec<u32> = of_parent.into_iter().filter(|&k| g.bounds.around(k as usize).any(|j| mine.contains(&(j as u32)))).collect();
        let mut away: Vec<f64> = of_child.iter().chain(&of_parent).map(|k| d2(at(k), pivot).sqrt()).collect();
        away.sort_by(f64::total_cmp);
        let limb = (of_child.len() as f64 / std::f64::consts::PI).sqrt();
        let reach = away[(away.len() * 95 / 100).min(away.len() - 1)];
        let within = within(g, pivot, reach);
        let near = (1.3 * reach + 1.0).powi(2);
        let over = over.iter().filter(|(k, way)| way.contains(&child) && d2(at(k), pivot) <= near).map(|o| o.0).collect();
        out.push(Cut { child, parent: d.parts[child].parent as usize, pivot, of_child, of_parent, over, limb, reach, within });
    }
    out
}

/// How far the nearest air is from `pivot` (cells, at most `most`).
fn within(g: &ModelGrid, pivot: [f64; 3], most: f64) -> f64 {
    let mut near = most * most;
    let range = |a: usize| (pivot[a] - most).floor() as i32..=(pivot[a] + most).ceil() as i32;
    for z in range(2) {
        for y in range(1) {
            for x in range(0) {
                if g.bounds.at([x, y, z]).is_none_or(|k| g.part[k] == 0) {
                    near = near.min(d2([x, y, z], pivot));
                }
            }
        }
    }
    near.sqrt()
}

/// The cells of `cells` in one piece (26 neighbours) with the one nearest `pivot`.
fn patch(g: &ModelGrid, cells: &[u32], pivot: [f64; 3]) -> Vec<u32> {
    let all: FxHashSet<u32> = cells.iter().copied().collect();
    let Some(&first) = cells.iter().min_by(|a, b| d2(g.bounds.cell(**a as usize), pivot).total_cmp(&d2(g.bounds.cell(**b as usize), pivot))) else {
        return Vec::new();
    };
    let mut seen: FxHashSet<u32> = FxHashSet::default();
    seen.insert(first);
    let mut queue = vec![first];
    while let Some(k) = queue.pop() {
        let c = g.bounds.cell(k as usize);
        for i in 0..27 {
            let q = [c[0] + i % 3 - 1, c[1] + i / 3 % 3 - 1, c[2] + i / 9 - 1];
            if let Some(j) = g.bounds.at(q).map(|j| j as u32) {
                if all.contains(&j) && seen.insert(j) {
                    queue.push(j);
                }
            }
        }
    }
    cells.iter().copied().filter(|k| seen.contains(k)).collect()
}

/// The colour of the first cell that is not the inside's (`inside`) going out from `pivot` through cell `c`; the inside's if there is none.
fn skin_over(g: &ModelGrid, c: [i32; 3], pivot: [f64; 3], inside: u8) -> u8 {
    let way = [0, 1, 2].map(|a| c[a] as f64 + 0.5 - pivot[a]);
    let l = way.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-6);
    for s in 1..=40 {
        let q = [0, 1, 2].map(|a| (c[a] as f64 + 0.5 + way[a] / l * 0.5 * s as f64).floor() as i32);
        match g.bounds.at(q).map_or(0, |k| g.cells[k]) {
            0 => break,
            m if m != inside => return m,
            _ => {}
        }
    }
    inside
}

/// `joints: "overlap"`: each joint's cells within the limb's radius of its pivot given to both its parts. The number of cells now held twice.
pub fn overlap(d: &mut ModelData) -> u64 {
    let Some(g) = ModelGrid::of(d) else { return 0 };
    let cuts = cuts(d, &g);
    let inside = d.interior.unwrap_or(0) as u8;
    let mut extra: Vec<FxHashMap<u32, u8>> = vec![Default::default(); d.parts.len()];
    for c in &cuts {
        // (a cell past the nearest skin: a step of the outline, no more)
        let r = (c.within + 1.0).min(c.reach + 0.5);
        let box_of = |a: usize| ((c.pivot[a] - r).floor() as i32, (c.pivot[a] + r).ceil() as i32);
        let ((x0, x1), (y0, y1), (z0, z1)) = (box_of(0), box_of(1), box_of(2));
        for z in z0..=z1 {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let Some(k) = g.bounds.at([x, y, z]).filter(|_| d2([x, y, z], c.pivot) <= r * r) else { continue };
                    let to = match g.part[k] as usize {
                        p if p == c.child + 1 => c.parent,
                        p if p == c.parent + 1 => c.child,
                        _ => continue,
                    };
                    // (the ball's outer cells show once the joint bends: the skin's colour over them, not the inside's)
                    let mut colour = g.cells[k];
                    if colour == inside && d2([x, y, z], c.pivot).sqrt() > r - 3.0 {
                        colour = skin_over(&g, [x, y, z], c.pivot, inside);
                    }
                    extra[to].insert(k as u32, colour);
                }
            }
        }
    }
    let mut shared = 0;
    for (p, extra) in extra.into_iter().enumerate().filter(|(_, e)| !e.is_empty()) {
        let mut cells = Vec::new();
        each_cell(d, p, |c, colour| cells.push((c, colour)));
        // (each once: a part that held some of them already, made so by the game that wrote it)
        let own: FxHashSet<[i32; 3]> = cells.iter().map(|c| c.0).collect();
        let mut more: Vec<(u32, u8)> = extra.into_iter().collect();
        more.sort_unstable();
        for (k, colour) in more {
            let c = g.bounds.cell(k as usize);
            if !own.contains(&c) {
                cells.push((c, colour));
                shared += 1;
            }
        }
        d.parts[p] = pack_part(&d.parts[p], &cells);
    }
    d.forget_bricks();
    shared
}
