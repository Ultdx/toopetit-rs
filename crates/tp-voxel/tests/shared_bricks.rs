//! A volume copied shares its bricks with its copy until one of the two writes there.

use std::sync::Arc;
use std::time::Instant;

use glam::IVec3;
use tp_voxel::{BrickKey, SparseVolume};

/// A volume of `n` bricks a side, none of one matter alone.
fn detailed(n: i32) -> SparseVolume {
    let mut v = SparseVolume::new(IVec3::splat(16 * n));
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let cells = Box::new(std::array::from_fn(|i| if i % 7 == (x + y + z) as usize % 7 { 0 } else { 1 + (i % 3) as u8 }));
                v.replace_brick_cells(BrickKey::new(x as u32, y as u32, z as u32), cells, None);
            }
        }
    }
    v
}

#[test]
fn a_copy_shares_its_bricks_until_one_is_written() {
    let mut v = detailed(4);
    let copy = v.clone();
    assert!(v.bricks.iter().all(|(k, b)| b.cells.same(&copy.bricks[k].cells)));
    let (at, was) = (IVec3::new(17, 33, 5), v.get(17, 33, 5));
    v.set(at.x, at.y, at.z, 9);
    assert_eq!((v.get(at.x, at.y, at.z), copy.get(at.x, at.y, at.z)), (9, was), "the copy is as it was");
    let own: Vec<BrickKey> = v.bricks.iter().filter(|(k, b)| !b.cells.same(&copy.bricks[*k].cells)).map(|(k, _)| *k).collect();
    assert_eq!(own, [BrickKey::from_voxel(at.x, at.y, at.z)], "the brick written alone is copied");
    // (cells cleared together: the same)
    let run: Vec<IVec3> = (0..16).map(|x| IVec3::new(x, 0, 0)).collect();
    v.clear_cells(&run);
    assert!(run.iter().all(|c| v.get(c.x, c.y, c.z) == 0) && copy.get(1, 0, 0) != 0);
    assert_eq!(v.bricks.iter().filter(|(k, b)| !b.cells.same(&copy.bricks[*k].cells)).count(), 2);
}

/// What one cell written costs a volume read elsewhere, and what writing many costs one nobody else reads (`--ignored --nocapture`, on a calm machine).
#[test]
#[ignore]
fn what_a_first_write_costs() {
    for n in [4, 8, 16] {
        let mut v = Arc::new(detailed(n));
        let mut ms = Vec::new();
        for k in 0..20 {
            let read = Arc::clone(&v);
            let t = Instant::now();
            Arc::make_mut(&mut v).set(k, 1, 1, 5);
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            drop(read);
        }
        ms.sort_by(f64::total_cmp);
        println!("a cell written in {} bricks read elsewhere: {:.3} ms (the middle of 20), {:.3} at most", n * n * n, ms[10], ms[19]);
    }
    let mut v = detailed(4);
    for _ in 0..3 {
        let t = Instant::now();
        for i in 0..2_000_000i32 {
            v.set(i & 63, (i >> 6) & 63, (i >> 12) & 63, 1 + (i % 5) as u8);
        }
        println!("a cell written where nobody else reads: {:.1} ns", t.elapsed().as_secs_f64() * 1e9 / 2e6);
    }
}
