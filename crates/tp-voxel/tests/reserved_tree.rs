//! A tree filled within what was reserved for it moves none of its tables.

use glam::IVec3;
use tp_voxel::{BRICK_CELLS, BrickTree, PackedCells};

#[test]
fn a_tree_filled_within_its_reserve_moves_nothing() {
    let (nodes, bricks) = (100_000, 40_000);
    let mut t = BrickTree::new(9, IVec3::ONE, IVec3::ZERO);
    let small = t.capacity();
    t.reserve(nodes, bricks);
    assert_eq!(t.capacity(), small, "asked for, not taken");
    let places = |t: &BrickTree| ([&t.kind, &t.child, &t.parent, &t.level, &t.open].map(|v| v.as_ptr()), t.stamp.as_ptr(), t.packed.capacity());
    let at = places(&t);
    let (mut most, mut packed) = (0, 0);
    let cells = PackedCells::of(&[1; BRICK_CELLS]);
    while t.count + 8 <= nodes {
        let before = t.capacity();
        let first = t.alloc(8);
        most = most.max(t.capacity() - before);
        for id in first..first + 8 {
            assert_eq!((t.kind[id], t.child[id], t.stamp[id]), (0, 0, 0));
            if packed < bricks {
                t.packed.insert(id, cells.clone());
                packed += 1;
            }
        }
    }
    assert_eq!(places(&t), at);
    assert!(most <= 4096, "{most} nodes at once");
    // (past it, twice as large each time, as a tree nothing was reserved for)
    while t.count <= nodes {
        t.alloc(8);
    }
    assert_eq!(t.capacity(), 2 * nodes);
}
