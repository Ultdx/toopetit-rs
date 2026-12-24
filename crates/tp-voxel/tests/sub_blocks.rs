//! The mask of a brick's sub-blocks, against its cells looked at one by one.

use std::time::Instant;

use tp_voxel::{BRICK_CELLS, subblock_mask_u64};

fn by_cells(cells: &[u8; BRICK_CELLS]) -> u64 {
    (0..BRICK_CELLS).filter(|&i| cells[i] != 0).fold(0, |m, i| m | 1 << ((i & 15) >> 2 | ((i >> 4 & 15) >> 2) << 2 | (i >> 8 >> 2) << 4))
}

/// As it was: four cells at a time.
fn by_fours(cells: &[u8; BRICK_CELLS]) -> u64 {
    let mut mask = 0u64;
    for i in 0..1024usize {
        if cells[4 * i..4 * i + 4] != [0; 4] {
            mask |= 1u64 << ((i & 3) | (((i >> 4) & 3) << 2) | ((i >> 8) << 4));
        }
    }
    mask
}

#[test]
fn a_bricks_sub_blocks_are_those_its_cells_are_in() {
    let mut seed = 3u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut bricks: Vec<[u8; BRICK_CELLS]> = Vec::new();
    for i in 0..BRICK_CELLS {
        let mut one = [0; BRICK_CELLS];
        one[i] = 1 + (i % 255) as u8;
        assert_eq!(subblock_mask_u64(&one), by_cells(&one), "cell {i} alone");
    }
    for case in 0..300u32 {
        let of = [2, 8, 64, 700, 4000][case as usize % 5];
        bricks.push(std::array::from_fn(|_| if next() % of == 0 { 1 + (next() % 255) as u8 } else { 0 }));
        let b = bricks.last().unwrap();
        assert_eq!(subblock_mask_u64(b), by_cells(b), "case {case}");
        assert_eq!(by_fours(b), by_cells(b));
    }
    for round in 0..2 {
        for (name, f) in [("by fours", by_fours as fn(&[u8; BRICK_CELLS]) -> u64), ("gathered", subblock_mask_u64)] {
            let t = Instant::now();
            let sum = (0..40).flat_map(|_| &bricks).fold(0u64, |s, b| s ^ f(std::hint::black_box(b)));
            println!("{name} {round}: {:.0} ns a brick ({sum:x})", t.elapsed().as_secs_f64() * 1e9 / (40.0 * bricks.len() as f64));
        }
    }
}
