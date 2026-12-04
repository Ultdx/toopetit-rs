//! An object sliced (`slice.rs`): each cell on its side of the plane and in one piece only, none lost; what the plane does not touch, and
//! the crumbs, left with the largest piece of their side.

use glam::DVec3;
use tp_math::{IVec3, Mulberry32};
use tp_physics::slice::{SLICE_CRUMB, Sliced, slice};
use tp_voxel::SparseVolume;

fn side(p: DVec3, n: DVec3, c: IVec3) -> bool {
    (c.as_dvec3() + 0.5 - p).dot(n.normalize()) >= 0.0
}

/// The sliced volume put together again: every cell from one piece only, its matter as it was, on its piece's side. The pieces' counts, the
/// object's first.
fn check(v: &SparseVolume, p: DVec3, n: DVec3, cut: Sliced) -> Vec<u64> {
    let mut kept = v.clone();
    for (key, cells) in cut.writes {
        match cells {
            Some(c) => kept.replace_brick_cells(key, c, None),
            None => kept.replace_brick_uniform(key, 0),
        }
    }
    let mut counts = vec![0u64];
    let mut again = SparseVolume::new(v.dims);
    kept.each(|x, y, z, m| {
        assert_eq!(side(p, n, IVec3::new(x, y, z)), cut.front, "a cell of the object on the other side");
        again.set(x, y, z, m);
        counts[0] += 1;
    });
    for s in cut.pieces {
        let lo = s.piece.lo;
        let mut count = 0;
        let mut piece = SparseVolume::new(s.piece.dims);
        for (k, c) in s.piece.bricks {
            piece.replace_brick_cells(k, c, None);
        }
        for (k, m) in s.piece.uniform {
            piece.replace_brick_uniform(k, m);
        }
        piece.each(|x, y, z, m| {
            let c = IVec3::new(x, y, z) + lo;
            assert_eq!(side(p, n, c), s.front, "a cell of a piece on the other side");
            assert_eq!(again.get(c.x, c.y, c.z), 0, "a cell in two pieces");
            again.set(c.x, c.y, c.z, m);
            count += 1;
        });
        assert_eq!(count, s.piece.count, "the piece's count");
        counts.push(count);
    }
    v.each(|x, y, z, m| assert_eq!(again.get(x, y, z), m, "a cell lost or changed"));
    assert_eq!(counts.iter().sum::<u64>(), v.solid_count, "cells lost or made");
    counts
}

fn filled(dims: [i32; 3], inside: impl Fn(IVec3) -> u8) -> SparseVolume {
    let mut v = SparseVolume::new(IVec3::from_array(dims));
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                let m = inside(IVec3::new(x, y, z));
                if m != 0 {
                    v.set(x, y, z, m);
                }
            }
        }
    }
    v
}

#[test]
fn a_block_parts_in_two_along_any_plane() {
    let mut rng = Mulberry32::new(7);
    // (a block whose sides are not whole bricks, half of one matter)
    let v = filled([50, 37, 61], |c| if c.x < 23 { 3 } else { 12 });
    for _ in 0..60 {
        let mut r = || rng.next_f64();
        let p = DVec3::new(10.0 + 30.0 * r(), 8.0 + 20.0 * r(), 10.0 + 40.0 * r());
        let n = DVec3::new(r() - 0.5, r() - 0.5, r() - 0.5);
        let counts = check(&v, p, n, slice(&v, p, n).expect("the plane goes through the block"));
        assert_eq!(counts.len(), 2, "{p:?} {n:?}: {counts:?}");
        assert!(counts[0] >= counts[1], "the largest stays the object");
    }
}

#[test]
fn a_plane_between_two_cells_of_whole_bricks_parts_them() {
    let v = filled([64, 32, 32], |_| 3);
    // (on the faces of the bricks, and inside them)
    for x in [16.0, 32.0, 33.0] {
        let counts = check(&v, DVec3::new(x, 0.0, 0.0), DVec3::X, slice(&v, DVec3::new(x, 0.0, 0.0), DVec3::X).unwrap());
        let (a, b) = (x as u64 * 1024, (64 - x as u64) * 1024);
        assert_eq!(counts, [a.max(b), a.min(b)]);
    }
}

#[test]
fn a_plane_that_parts_nothing_slices_nothing() {
    let v = filled([40, 20, 20], |c| if c.x < 12 || c.x >= 28 { 3 } else { 0 });
    // (beside the object, and through the gap between its two parts)
    for x in [-3.0, 45.0, 20.0] {
        assert!(slice(&v, DVec3::new(x, 10.0, 10.0), DVec3::X).is_none(), "at {x}");
    }
    assert!(slice(&v, DVec3::splat(10.0), DVec3::ZERO).is_none(), "no direction");
}

#[test]
fn legs_come_off_one_by_one_and_what_the_plane_misses_stays() {
    // (a table: a top on four legs; a loose block beside it that the plane passes over)
    let leg = |c: IVec3| (c.x < 4 || c.x >= 56) && (c.z < 4 || c.z >= 36) && c.x < 60 && c.z < 40;
    let v = filled([100, 48, 40], |c| {
        if c.x < 60 && c.y >= 40 || leg(c) {
            3
        } else if c.x >= 80 && c.y < 8 {
            12
        } else {
            0
        }
    });
    let (p, n) = (DVec3::new(0.0, 20.0, 0.0), DVec3::Y);
    let counts = check(&v, p, n, slice(&v, p, n).unwrap());
    // (the top with its legs' upper halves; the loose block with one lower leg, the other three on their own)
    let (low, block) = (4 * 4 * 20, 20 * 8 * 40);
    assert_eq!(counts[0], v.solid_count - 4 * low - block);
    let mut rest = counts[1..].to_vec();
    rest.sort_unstable();
    assert_eq!(rest, [low, low, low, low + block]);
}

#[test]
fn no_crumb_becomes_an_object() {
    // (a block with spikes of one cell: the plane cuts them off)
    let v = filled([40, 30, 40], |c| u8::from(c.y < 20 || (c.y < 24 && c.x % 5 == 0 && c.z % 5 == 0)) * 3);
    let (p, n) = (DVec3::new(0.0, 20.0, 0.0), DVec3::Y);
    let counts = check(&v, p, n, slice(&v, p, n).unwrap());
    assert!(counts.len() == 2 && counts[1] >= SLICE_CRUMB as u64, "{counts:?}");
}
