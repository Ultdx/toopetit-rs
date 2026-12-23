//! The boxes of the body of what a cut leaves. A bough and its leaves told chunk by chunk came to hundreds of boxes, a pine felled to thousands: some forty bodies in
//! a heap, all against all, cost 20 ms a step. The foliage about wood makes none: it weighs, and the piece lies on its wood, as a felled tree does. Nothing but foliage
//! is a few coarse ones.

use glam::{DVec3, IVec3};
use rustc_hash::FxHashMap;
use tp_physics::airy_box;
use tp_voxel::{Shape, SparseVolume};

/// The boxes at most of a piece's wood where it carries foliage, of one with none, and of one that is foliage alone.
const WOOD: usize = 24;
const BARE: usize = 48;
const LEAVES: usize = 6;

/// How many times as many for a piece that lay on a corner of them, none of its matter there: held in the air by a box of leaves half a metre from the next leaf.
const MANY: usize = 8;

/// `shapes` as few boxes, their mass, its middle and its inertia kept. `few`: or [`MANY`] times as many.
pub(crate) fn few_boxes(shapes: Vec<Shape>, few: bool) -> Vec<Shape> {
    let most = |n: usize| if few { n } else { MANY * n };
    let (airy, solid): (Vec<Shape>, Vec<Shape>) = shapes.into_iter().partition(|s| airy_box(s.mass, s.min, s.max));
    if solid.is_empty() {
        return gather(airy, most(LEAVES));
    }
    let mut out = gather(solid, most(if airy.is_empty() { BARE } else { WOOD }));
    for a in airy {
        let near = |s: &Shape| (s.com - a.com).length_squared();
        if let Some(s) = out.iter_mut().min_by(|x, y| near(x).total_cmp(&near(y))) {
            *s = Shape { min: s.min, max: s.max, ..joined(s, &a) };
        }
    }
    out
}

/// The points by which a piece told by many boxes touches what stands: on its matter itself, within `shapes` (its wood's boxes, or its leaves'). By cubes of
/// 16 cells, or of twice, four times that until there are few enough of them, the outermost cell each way (body frame, m, with what way it faces).
pub(crate) fn matter_points(v: &SparseVolume, shapes: &[Shape]) -> Vec<Vec<(DVec3, DVec3)>> {
    const WAYS: [IVec3; 6] = [IVec3::NEG_X, IVec3::X, IVec3::NEG_Y, IVec3::Y, IVec3::NEG_Z, IVec3::Z];
    let mut cubes: std::collections::BTreeMap<[i32; 3], [Option<IVec3>; 6]> = Default::default();
    let mut add = |k: [i32; 3], c: IVec3| {
        let e = cubes.entry(k).or_default();
        for (e, w) in e.iter_mut().zip(WAYS) {
            if e.is_none_or(|b| b.dot(w) < c.dot(w)) {
                *e = Some(c);
            }
        }
    };
    v.each(|x, y, z, _| {
        let c = IVec3::new(x, y, z);
        // (a cell within the matter faces nothing)
        if WAYS.iter().any(|w| v.get(x + w.x, y + w.y, z + w.z) == 0) && shapes.iter().any(|s| c.cmpge(s.min).all() && c.cmplt(s.max).all()) {
            add(c.to_array().map(|c| c >> 4), c);
        }
    });
    while 6 * cubes.len() > tp_physics::PIECE_POINTS {
        let mut twice: std::collections::BTreeMap<[i32; 3], [Option<IVec3>; 6]> = Default::default();
        for (k, of) in cubes {
            let e: &mut [Option<IVec3>; 6] = twice.entry(k.map(|k| k >> 1)).or_default();
            for ((e, c), w) in e.iter_mut().zip(of).zip(WAYS) {
                if e.is_none_or(|b| c.is_some_and(|c| b.dot(w) < c.dot(w))) {
                    *e = c;
                }
            }
        }
        cubes = twice;
    }
    let point = |(c, w): (Option<IVec3>, IVec3)| c.map(|c| ((c.as_dvec3() + 0.5 + 0.5 * w.as_dvec3()) * 0.01, w.as_dvec3()));
    cubes.into_values().map(|of| of.into_iter().zip(WAYS).filter_map(point).collect()).collect()
}

/// Past this many boxes, those with their middles in a same cube of 16 cells are gathered first.
const PAIRED: usize = 256;

/// Boxes gathered two by two until `most` are left, each time the two whose common box adds the least room: along a slanted bough, neighbours; never across a fork.
fn gather(shapes: Vec<Shape>, most: usize) -> Vec<Shape> {
    let mut out = shapes;
    let mut side = 16;
    while out.len() > most.max(PAIRED) {
        let mut cubes: FxHashMap<[i32; 3], usize> = FxHashMap::default();
        let mut kept: Vec<Shape> = Vec::new();
        for s in out {
            let at = (s.min + s.max).map(|c| c.div_euclid(2 * side)).to_array();
            match cubes.get(&at) {
                Some(&k) => kept[k] = joined(&kept[k], &s),
                None => {
                    cubes.insert(at, kept.len());
                    kept.push(s);
                }
            }
        }
        out = kept;
        side *= 2;
    }
    let room = |lo: IVec3, hi: IVec3| (hi - lo).as_i64vec3().element_product();
    let added = |a: &Shape, b: &Shape| room(a.min.min(b.min), a.max.max(b.max)) - room(a.min, a.max) - room(b.min, b.max);
    // (each box's best partner, looked for again when that one has changed)
    let best = |out: &[Shape], i: usize| (0..out.len()).filter(|&j| j != i).map(|j| (added(&out[i], &out[j]), j)).min();
    let mut with: Vec<Option<(i64, usize)>> = (0..if out.len() > most { out.len() } else { 0 }).map(|i| best(&out, i)).collect();
    while out.len() > most {
        let Some((i, (_, j))) = with.iter().enumerate().filter_map(|(i, w)| w.map(|w| (i, w))).min_by_key(|(i, w)| (w.0, *i)) else { break };
        let (i, j) = (i.min(j), i.max(j));
        out[i] = joined(&out[i], &out[j]);
        let last = out.len() - 1;
        out.swap_remove(j);
        with.swap_remove(j);
        with[i] = best(&out, i);
        for k in 0..out.len() {
            match with[k] {
                Some((_, w)) if k != i && (w == i || w == j) => with[k] = best(&out, k),
                // (moved into the place of the one that is gone)
                Some((c, w)) if w == last => with[k] = Some((c, j)),
                _ => {}
            }
            if k != i {
                let c = added(&out[k], &out[i]);
                if with[k].is_none_or(|w| c < w.0) {
                    with[k] = Some((c, i));
                }
            }
        }
    }
    out
}

/// One box about two, with the mass of both (parallel axes).
fn joined(a: &Shape, b: &Shape) -> Shape {
    let mass = a.mass + b.mass;
    let com = if mass > 0.0 { (a.com * a.mass + b.com * b.mass) / mass } else { a.com };
    let shift = |s: &Shape| {
        let d = s.com - com;
        s.mass * (DVec3::splat(d.length_squared()) - d * d)
    };
    Shape { min: a.min.min(b.min), max: a.max.max(b.max), mass, com, inertia: a.inertia + b.inertia + shift(a) + shift(b) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(at: IVec3, side: i32, density: f64) -> Shape {
        let m = f64::from(side).powi(3) * 1e-6 * density;
        let i = m * (f64::from(side) * 0.01).powi(2) / 6.0;
        Shape { min: at, max: at + side, mass: m, com: (at.as_dvec3() + f64::from(side) * 0.5) * 0.01, inertia: DVec3::splat(i) }
    }

    /// A bough of 40 boxes and its 300 tufts: some boxes, about its wood alone, with all of its weight; its tufts alone, a few.
    #[test]
    fn a_boughs_boxes_are_few_and_weigh_all_of_it() {
        let wood: Vec<Shape> = (0..40).map(|k| cube(IVec3::new(8 * k, k, 0), 8, 600.0)).collect();
        let tufts: Vec<Shape> = (0..300).map(|k| cube(IVec3::new(k % 20 * 16, 20 + k / 100 * 16, k / 20 % 5 * 16), 8, 40.0)).collect();
        let sum = |l: &[Shape]| l.iter().map(|s| s.mass).sum::<f64>();
        let whole = |l: &[Shape]| l[1..].iter().fold(l[0].clone(), |a, s| joined(&a, s));
        let all: Vec<Shape> = wood.iter().chain(&tufts).cloned().collect();
        let few = few_boxes(all.clone(), true);
        assert!((2..=WOOD).contains(&few.len()), "{} boxes", few.len());
        assert!((sum(&few) - sum(&all)).abs() < 1e-9);
        let (a, b) = (whole(&all), whole(&few));
        assert!(a.com.distance(b.com) < 1e-9 && a.inertia.distance(b.inertia) < 1e-9 * a.inertia.length());
        assert_eq!((b.min, b.max), (IVec3::ZERO, IVec3::new(320, 47, 8)), "about its wood");
        let few = few_boxes(tufts.clone(), true);
        assert!((1..=LEAVES).contains(&few.len()) && (sum(&few) - sum(&tufts)).abs() < 1e-9, "{} boxes", few.len());
        assert_eq!(few_boxes(wood[..5].to_vec(), true).len(), 5, "few already: as they are");
        // (a slanted bough: its boxes stay by its wood, in less than three times its room)
        let slanted: Vec<Shape> = (0..120).map(|k| cube(IVec3::new(4 * k, 3 * k, k), 8, 600.0)).chain(tufts).collect();
        let few = few_boxes(slanted, true);
        let room: i64 = few.iter().map(|s| (s.max - s.min).as_i64vec3().element_product()).sum();
        assert!(few.len() <= WOOD && room < 3 * 120 * 512, "{} boxes, {room}", few.len());
    }
}
