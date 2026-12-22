//! `SparseVolume::clear_cells` and `read_cells` (a crater's millions of cells, a brick looked up once a run) against `set(…, 0)` and `get`
//! cell by cell: the same volume after (bricks, uniform bricks, counts, revisions, dirty bricks, written rows, directory), the same
//! matter read. Uniform, detailed and edge bricks; runs in a row and scattered cells; cells repeated and outside.

use std::sync::Arc;

use tp_math::IVec3;
use tp_voxel::slab::ColumnDirectory;
use tp_voxel::{BrickKey, SparseVolume};

/// A volume of 40 × 37 × 50 cells (edge bricks clipped): uniform bricks of stone, detailed ones of a few matters, air, and a
/// directory over its columns.
fn volume() -> SparseVolume {
    let mut v = SparseVolume::new(IVec3::new(40, 37, 50));
    v.dir = Some(Arc::new(ColumnDirectory::new(3)));
    v.enable_written_y();
    for bz in 0..4u32 {
        for by in 0..3u32 {
            for bx in 0..3u32 {
                let key = BrickKey::new(bx, by, bz);
                match (bx + 2 * by + 3 * bz) % 4 {
                    0 => v.set_uniform(key, 7),
                    1 => {
                        for i in 0..4096i32 {
                            let (x, y, z) = (bx as i32 * 16 + i % 16, by as i32 * 16 + (i / 16) % 16, bz as i32 * 16 + i / 256);
                            if (x * 7 + y * 13 + z * 3) % 5 != 0 {
                                v.set(x, y, z, 1 + ((x + y + z) % 3) as u8);
                            }
                        }
                    }
                    2 => v.set_uniform(key, 9),
                    _ => {}
                }
            }
        }
    }
    v.dirty.clear();
    v.take_written_y();
    v
}

/// What the two volumes hold and have counted, to compare.
fn state(v: &mut SparseVolume) -> String {
    let mut keys: Vec<BrickKey> = v.bricks.keys().chain(v.uniform.keys()).copied().collect();
    keys.sort_by_key(|k| k.coords());
    keys.dedup();
    let mut out = format!("solid {} revision {} written {:?}\n", v.solid_count, v.revision, v.written_y);
    for k in keys {
        let cells = v.bricks.get(&k).map(|b| (b.revision, b.cells.iter().map(|&m| m as u64).sum::<u64>(), b.cells.to_vec()));
        let dir = v.dir.as_ref().map(|d| d.counter(k));
        let count = v.brick_count(k);
        out += &format!("{:?}: uniform {:?} count {count} dirty {} dir {dir:?} brick {:?}\n", k.coords(), v.uniform.get(&k), v.dirty.contains(&k), cells);
    }
    out
}

/// Cells of a crater's kind: a ball's in z, y, x order, then scattered ones (some repeated, some outside).
fn cells() -> Vec<IVec3> {
    let mut out = Vec::new();
    let c = IVec3::new(20, 18, 25);
    for z in 0..50 {
        for y in 0..37 {
            for x in 0..40 {
                let d = IVec3::new(x, y, z) - c;
                if d.x * d.x + d.y * d.y + d.z * d.z < 17 * 17 {
                    out.push(IVec3::new(x, y, z));
                }
            }
        }
    }
    let mut s = 12345u32;
    for _ in 0..3000 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        out.push(IVec3::new((s >> 8) as i32 % 44 - 2, (s >> 14) as i32 % 41 - 2, (s >> 20) as i32 % 54 - 2));
    }
    out.extend_from_within(100..400);
    out
}

#[test]
fn clearing_cells_leaves_the_volume_as_setting_them_to_air_one_by_one() {
    let cells = cells();
    let (mut a, mut b) = (volume(), volume());
    for c in &cells {
        a.set(c.x, c.y, c.z, 0);
    }
    let changed = b.clear_cells(&cells);
    assert!(changed > 10_000, "{changed} cells cleared");
    assert_eq!(state(&mut a), state(&mut b));
}

#[test]
fn reading_cells_reads_what_get_does() {
    let cells = cells();
    let v = volume();
    let mut read = Vec::new();
    v.read_cells(&cells, &mut read);
    let each: Vec<u8> = cells.iter().map(|c| v.get(c.x, c.y, c.z)).collect();
    assert_eq!(read, each);
    assert!(each.iter().filter(|&&m| m != 0).count() > 10_000);
}

/// A whole brick of one matter emptied at once: the volume its cells emptied one by one leave; nothing where there is no such brick.
#[test]
fn a_whole_brick_emptied_at_once_is_its_cells_emptied() {
    let (mut a, mut b) = (volume(), volume());
    let keys: Vec<_> = a.uniform.keys().copied().collect();
    assert!(!keys.is_empty());
    for (i, &key) in keys.iter().enumerate() {
        let cells: Vec<IVec3> = (0..4096).map(|i| IVec3::from_array(key.coords().map(|v| v as i32 * 16)) + IVec3::new(i & 15, (i >> 4) & 15, i >> 8)).collect();
        assert_eq!(a.clear_whole(key) as usize, b.clear_cells(&cells), "brick {i}");
        assert_eq!(a.clear_whole(key), 0);
    }
    let detailed = *a.bricks.keys().next().unwrap();
    assert_eq!(a.clear_whole(detailed), 0);
    assert_eq!(state(&mut a), state(&mut b));
}
