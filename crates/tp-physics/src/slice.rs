//! An object parted along a plane, no matter lost: each cell goes to the side its centre is on, what the plane no longer joins becomes a
//! piece. Everything is in the object's cells, whatever their size in the world. (The oracle has no such cut: its blade removes matter.)

use glam::{DVec3, IVec3};
use rustc_hash::FxHashSet;
use tp_voxel::{BRICK_CELLS, BrickKey, SparseVolume};

use crate::parts::{PartPiece, all_parts, node_of, on_threads, part_count, part_piece, read_parts, volume_parts};

/// A piece of fewer cells than this stays with the largest one of its side: no crumb becomes an object.
pub const SLICE_CRUMB: usize = 27;

/// A piece of a sliced object: its bricks and where they were (`PartPiece::lo`), and the side of the plane it is on.
pub struct SlicePiece {
    pub piece: PartPiece,
    /// On the side the normal points to.
    pub front: bool,
}

/// An object sliced: the bricks of what stays the object as they are now (`None`: emptied), which side it is on, and the other pieces.
pub struct Sliced {
    pub writes: Vec<(BrickKey, Option<Box<[u8; BRICK_CELLS]>>)>,
    pub front: bool,
    pub pieces: Vec<SlicePiece>,
}

const AROUND: [IVec3; 6] = [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];

/// A brick's cells, those out of the volume's box empty (a uniform brick may stick out of it).
fn cells_of(v: &SparseVolume, key: BrickKey) -> Box<[u8; BRICK_CELLS]> {
    let mut cells = v.brick_data(key);
    let room = v.dims - IVec3::from_array(key.coords().map(|c| c as i32 * 16));
    if room.min_element() < 16 {
        for (i, m) in cells.iter_mut().enumerate() {
            if i as i32 & 15 >= room.x || i as i32 >> 4 & 15 >= room.y || i as i32 >> 8 >= room.z {
                *m = 0;
            }
        }
    }
    cells
}

/// `v` parted by the plane through `point` (cells) across `normal`. The largest piece stays the object. Parts the plane does not touch stay
/// with the largest piece of their side. `None` when nothing is cut: the plane misses the matter, or passes where nothing joins its sides.
pub fn slice(v: &SparseVolume, point: DVec3, normal: DVec3) -> Option<Sliced> {
    let n = normal.try_normalize()?;
    let side = |c: DVec3| (c - point).dot(n);
    // 1. Each side's matter: whole bricks as they are, those the plane crosses cell by cell. What the plane parts: the cells with matter
    // across it.
    let mut halves = [SparseVolume::new(v.dims), SparseVolume::new(v.dims)];
    let mut touched: [FxHashSet<IVec3>; 2] = Default::default();
    let mut keys: Vec<BrickKey> = v.bricks.keys().copied().chain(v.uniform.iter().filter(|e| *e.1 != 0).map(|e| *e.0)).collect();
    keys.sort_unstable();
    // (the farthest a brick's cell centres lie from its middle along the normal; a cell one step from the plane may be parted there)
    let reach = 7.5 * (n.x.abs() + n.y.abs() + n.z.abs());
    // (each brick's cells on the two sides, and those of them the plane parts; read on every thread)
    type Parted = ([Option<Box<[u8; BRICK_CELLS]>>; 2], [Vec<IVec3>; 2]);
    let parted = on_threads(&keys, 8, |&key| -> Parted {
        let corner = IVec3::from_array(key.coords().map(|c| c as i32 * 16));
        let middle = side(corner.as_dvec3() + 8.0);
        let half = usize::from(middle > 0.0);
        let cells = cells_of(v, key);
        let mut out: Parted = Default::default();
        if middle.abs() > reach + 1.0 {
            out.0[half] = Some(cells);
            return out;
        }
        let mut parted = [Box::new([0u8; BRICK_CELLS]), Box::new([0u8; BRICK_CELLS])];
        let mut any = [false; 2];
        for (i, &m) in cells.iter().enumerate().filter(|e| *e.1 != 0) {
            let c = corner + IVec3::new(i as i32 & 15, i as i32 >> 4 & 15, i as i32 >> 8);
            let d = side(c.as_dvec3() + 0.5);
            let front = usize::from(d >= 0.0);
            parted[front][i] = m;
            any[front] = true;
            if d.abs() > 1.0 {
                continue;
            }
            let across = |q: IVec3| usize::from(side(q.as_dvec3() + 0.5) >= 0.0) != front && v.get(q.x, q.y, q.z) != 0;
            if AROUND.iter().any(|a| across(c + *a)) {
                out.1[front].push(c);
            }
        }
        for (f, cells) in parted.into_iter().enumerate() {
            out.0[f] = any[f].then_some(cells);
        }
        out
    });
    for (key, (cells, cut)) in keys.iter().zip(parted) {
        for (f, (cells, cut)) in cells.into_iter().zip(cut).enumerate() {
            if let Some(c) = cells {
                halves[f].replace_brick_cells(*key, c, None);
            }
            touched[f].extend(cut);
        }
    }
    if touched[0].is_empty() {
        return None;
    }
    // 2. The connected parts of each side; those the plane does not touch, and the crumbs, with the largest one it does.
    let mut memos = [read_parts(&halves[0]), read_parts(&halves[1])];
    let mut found: Vec<(usize, usize, Vec<u64>)> = Vec::new();
    for f in 0..2 {
        let (half, memo) = (&halves[f], &mut memos[f]);
        let mut cut_nodes: FxHashSet<u64> = FxHashSet::default();
        for c in &touched[f] {
            let key = BrickKey::from_voxel(c.x, c.y, c.z);
            if let Some(p) = volume_parts(half, key, memo) {
                cut_nodes.insert(node_of(key, p.labels[((c.x & 15) + 16 * (c.y & 15) + 256 * (c.z & 15)) as usize]));
            }
        }
        let parts: Vec<(usize, bool, Vec<u64>)> = all_parts(half, memo)
            .into_iter()
            .map(|nodes| (part_count(half, &nodes, memo), nodes.iter().any(|n| cut_nodes.contains(n)), nodes))
            .collect();
        let main = (0..parts.len()).filter(|&i| parts[i].1).max_by_key(|&i| (parts[i].0, std::cmp::Reverse(i)))?;
        let mut whole = (0, f, Vec::new());
        for (i, (count, cut, nodes)) in parts.into_iter().enumerate() {
            if i == main || !cut || count < SLICE_CRUMB {
                whole.0 += count;
                whole.2.extend(nodes);
            } else {
                found.push((count, f, nodes));
            }
        }
        found.push(whole);
    }
    // 3. The largest stays the object, its bricks written as they are now; the others are pieces.
    let kept = (0..found.len()).max_by_key(|&i| (found[i].0, std::cmp::Reverse(i)))?;
    let (_, side_kept, nodes) = found.swap_remove(kept);
    let mut stays: rustc_hash::FxHashMap<BrickKey, Vec<u16>> = Default::default();
    for node in nodes {
        stays.entry(BrickKey((node / 65_536) as u32)).or_default().push((node % 65_536) as u16);
    }
    let mut all: Vec<BrickKey> = v.bricks.keys().copied().chain(v.uniform.iter().filter(|e| *e.1 != 0).map(|e| *e.0)).collect();
    all.sort_unstable();
    let (half, memo) = (&halves[side_kept], &memos[side_kept]);
    // (what each brick is now, `None` as it was)
    let written = on_threads(&all, 8, |&key| -> Option<Option<Box<[u8; BRICK_CELLS]>>> {
        let (Some(labels), Some(Some(parts))) = (stays.get(&key), memo.get(&key.0)) else { return Some(None) };
        let (was, half) = (cells_of(v, key), cells_of(half, key));
        let mut now = Box::new([0u8; BRICK_CELLS]);
        for i in 0..BRICK_CELLS {
            if half[i] != 0 && labels.contains(&parts.labels[i]) {
                now[i] = half[i];
            }
        }
        (now[..] != was[..]).then_some(Some(now))
    });
    let writes = all.into_iter().zip(written).filter_map(|(key, w)| Some((key, w?))).collect();
    let pieces = found.into_iter().map(|(_, f, nodes)| SlicePiece { piece: part_piece(&halves[f], &nodes, &mut memos[f]), front: f == 1 }).collect();
    Some(Sliced { writes, front: side_kept == 1, pieces })
}
