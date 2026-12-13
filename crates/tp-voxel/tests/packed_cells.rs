//! A node's cells kept small (`PackedCells`) come back as they were.

use tp_voxel::BRICK_CELLS;
use tp_voxel::tree::{BrickTree, PackedCells};

#[test]
fn packed_cells_come_back_as_they_were() {
    let mut seed = 7u32;
    let mut draw = |n: usize| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as usize % n
    };
    // (matters, the part of its rows of several of them out of 256, the bytes at most)
    for (matters, rows, most) in [(1, 256, 330), (2, 256, 850), (3, 256, 1400), (4, 90, 720), (5, 256, 2400), (16, 256, 2400), (16, 90, 1100), (17, 256, 4500), (200, 256, 4500), (200, 10, 500)] {
        let list: Vec<u8> = (0..matters).map(|i| (i * 37 % 251) as u8).collect();
        let mut cells = Box::new([0u8; BRICK_CELLS]);
        for (r, row) in cells.chunks_exact_mut(16).enumerate() {
            let one = list[draw(matters)];
            row.iter_mut().for_each(|c| *c = if r < rows { list[draw(matters)] } else { one });
        }
        let p = PackedCells::of(&cells);
        assert!(p.size() <= most, "{matters} matters, {rows} rows: {} bytes", p.size());
        assert_eq!(p.cells(), cells, "{matters} matters");
        assert!(p.iter().eq(cells.iter()), "{matters} matters, one by one");
        assert_eq!(p.mask, tp_voxel::subblock_mask(&cells));
    }
}

#[test]
fn a_node_answers_the_same_once_packed() {
    let mut t = BrickTree::new(0, glam::IVec3::ONE, glam::IVec3::ZERO);
    let id = t.alloc(1);
    t.kind[id] = -1;
    t.roots[0] = id as i32;
    let mut cells = Box::new([0u8; BRICK_CELLS]);
    cells.iter_mut().enumerate().for_each(|(i, c)| *c = if i / 256 < 5 { 3 } else { 0 });
    t.put_cells(id, Some(cells.clone()));
    let masks = |t: &BrickTree| {
        let (mut mask, mut own) = (vec![0u32; 2 * t.capacity()], vec![0u32; 2 * t.capacity()]);
        tp_voxel::tree::occupancy(t, [id], &mut mask, &mut own, None);
        (own[2 * id], own[2 * id + 1])
    };
    let before = masks(&t);
    let held = t.bricks[&id].clone();
    let other = std::sync::Arc::new(*held);
    assert!(t.keep_packed(id, &other, PackedCells::of(&held)).is_none(), "cells written since are not replaced");
    assert!(t.keep_packed(id, &held, PackedCells::of(&held)).is_some());
    assert!(t.bricks.is_empty() && t.stats().bricks == 1);
    assert_eq!((masks(&t), t.get(2, 2, 4), t.get(2, 2, 5)), (before, 3, 0));
    assert_eq!(t.cells(id).unwrap().as_slice(), cells.as_slice());
    t.put_cells(id, None);
    assert!(t.cells(id).is_none() && t.packed.is_empty());
}
