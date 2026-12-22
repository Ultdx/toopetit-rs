//! `tp-bench fine`: what a cut costs as the cells get smaller, from 1 cm to 1 mm. The engine's cell is a centimetre: a cut ten times larger
//! in it is the same cut in cells of a millimetre. Four ways, on the same solid block:
//!
//! - `cells`: every cell of the box around the shape asked, those taken noted one by one (the way of the oracle);
//! - `bricks`: the engine's (`apply_shape_to_volume`): rows by spans, whole bricks at once;
//! - `tree`: blocks of 16³, 64³, 256³ … cells, each four times the last: a whole one is one entry, only what the surface crosses is opened,
//!   a brick with one matter and air kept as a bit a cell;
//! - `shapes`: the shape alone kept, each brick made when it is read (what one brick costs under so many cuts).
//!
//! `tp-bench fine [--sizes=1,2,4,10] [--cells-most=300] [--rounds=3]` (`--cells-most`: the box past which `cells` is left out, in millions)

use std::process::ExitCode;
use std::time::Instant;

use glam::{DQuat, DVec3, IVec3};
use tp_voxel::{BRICK_CELLS, BrickKey, SparseVolume};
use tp_world::shape_raster::ShapeRaster;
use tp_world::taken::Taken;
use tp_world::transactions::{TargetVolume, apply_shape_to_volume, shape_contains, shape_world_aabb};
use tp_world::{ModifyOp, ModifyShape};

use crate::flag_value;

/// The cuts, in metres, inside a block 1.28 m wide.
fn cuts(k: f64) -> [(&'static str, ModifyShape); 3] {
    let c = DVec3::splat(0.64 * k).to_array();
    let n = DVec3::new(0.36, 0.48, 0.8).to_array();
    [
        ("ball, 40 cm", ModifyShape::Sphere { center: c, radius_m: 0.2 * k }),
        ("bore, 60 x 20 cm", ModifyShape::Blade { center: c, normal: n, half_width_m: 0.3 * k, half_thickness_m: 0.1 * k }),
        ("blade, 1.2 m x 2 cm", ModifyShape::Blade { center: c, normal: n, half_width_m: 0.6 * k, half_thickness_m: 0.01 * k }),
    ]
}

fn block(side: i32) -> SparseVolume {
    let mut v = SparseVolume::new(IVec3::splat(side));
    let n = (side / 16) as u32;
    for x in 0..n {
        for y in 0..n {
            for z in 0..n {
                v.set_uniform(BrickKey::new(x, y, z), 1);
            }
        }
    }
    v.dirty.clear();
    v
}

/// Four times a side at each level over the bricks.
enum Node {
    Full,
    Empty,
    Open(Box<[Node; 64]>),
    Bits(Box<[u64; 64]>),
}

struct Cost {
    visited: u64,
    taken: u64,
    bricks: u64,
    opened: u64,
}

fn cut_tree(node: &mut Node, at: IVec3, side: i32, s: &ShapeRaster<'_>, cost: &mut Cost) {
    cost.visited += 1;
    if matches!(node, Node::Empty) || !s.meets(at, at + side - 1) {
        return;
    }
    if s.whole(at, at + side - 1) {
        if matches!(node, Node::Full) {
            cost.taken += (side as u64).pow(3);
        }
        *node = Node::Empty;
        return;
    }
    if side == 16 {
        if matches!(node, Node::Full) {
            *node = Node::Bits(Box::new([u64::MAX; 64]));
        }
        let Node::Bits(bits) = node else { return };
        cost.bricks += 1;
        for z in 0..16 {
            for y in 0..16 {
                let Some((a, b)) = s.row(at.x, at.x + 15, at.y + y, at.z + z) else { continue };
                let row = (u32::MAX >> (31 - (b - a)) << (a - at.x)) as u64;
                let i = (y + 16 * z) as usize;
                let word = &mut bits[i >> 2];
                let mask = row << (16 * (i & 3));
                cost.taken += u64::from((*word & mask).count_ones());
                *word &= !mask;
            }
        }
        return;
    }
    if matches!(node, Node::Full) {
        *node = Node::Open(Box::new(std::array::from_fn(|_| Node::Full)));
    }
    let Node::Open(kids) = node else { return };
    cost.opened += 1;
    let q = side / 4;
    for (i, kid) in kids.iter_mut().enumerate() {
        let i = i as i32;
        cut_tree(kid, at + IVec3::new(i & 3, (i >> 2) & 3, i >> 4) * q, q, s, cost);
    }
}

fn best(rounds: usize, mut f: impl FnMut() -> f64) -> f64 {
    (0..rounds).map(|_| f()).fold(f64::INFINITY, f64::min)
}

pub fn run(args: &[String]) -> ExitCode {
    let number = |name: &str, d: f64| flag_value(args, name).and_then(|s| s.parse().ok()).unwrap_or(d);
    let sizes: Vec<i32> = flag_value(args, "sizes").unwrap_or("1,2,4,10").split(',').filter_map(|s| s.parse().ok()).collect();
    let (most, rounds) = (number("cells-most", 300.0) * 1e6, number("rounds", 3.0) as usize);
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    println!("cell mm | cut                 |   cells taken | cells ms | bricks ms | tree ms | bricks crossed / whole | 4 KB a brick | a bit a cell");
    for &k in &sizes {
        for (name, shape) in cuts(f64::from(k)) {
            let side = 128 * k;
            let (lo, hi) = shape_world_aabb(&shape);
            let (a, b) = ((lo * 100.0).floor().as_ivec3().max(IVec3::ZERO), (hi * 100.0).ceil().as_ivec3().min(IVec3::splat(side)));
            let size = (b - a).as_dvec3().element_product();
            let cells = (size <= most).then(|| {
                best(rounds.min(2), || {
                    let t = Instant::now();
                    let mut taken = Vec::new();
                    for y in a.y..b.y {
                        for z in a.z..b.z {
                            for x in a.x..b.x {
                                let c = IVec3::new(x, y, z);
                                if shape_contains(&shape, (c.as_dvec3() + 0.5) * 0.01) {
                                    taken.push(c);
                                }
                            }
                        }
                    }
                    std::hint::black_box(taken.len());
                    ms(t)
                })
            });
            let full = block(side);
            let (mut count, mut crossed, mut whole) = (0, 0, 0);
            let bricks = best(rounds, || {
                let mut v = full.clone();
                let mut taken = Taken::default();
                let t = Instant::now();
                count = apply_shape_to_volume(TargetVolume::Column(0, 0), &mut v, DVec3::ZERO, DQuat::IDENTITY, &shape, ModifyOp::Remove, 0, None, None, 1, Some(&mut taken));
                let t = ms(t);
                (crossed, whole) = (v.bricks.len(), taken.whole.len());
                t
            });
            let mut root = 16;
            while root < side {
                root *= 4;
            }
            let mut cost = Cost { visited: 0, taken: 0, bricks: 0, opened: 0 };
            let tree = best(rounds, || {
                let mut node = Node::Full;
                cost = Cost { visited: 0, taken: 0, bricks: 0, opened: 0 };
                let s = ShapeRaster::new(&shape, DVec3::ZERO, DQuat::IDENTITY);
                let t = Instant::now();
                cut_tree(&mut node, IVec3::ZERO, root, &s, &mut cost);
                std::hint::black_box(&node);
                ms(t)
            });
            // (the engine reads a blade in the box of its half width: the few cells of its rims past that box stay)
            assert!(cost.taken.abs_diff(count) * 500 <= count, "{name} at {k}: the tree takes {} cells, the bricks {count}", cost.taken);
            println!(
                "{:>7.1} | {name:<19} | {count:>13} | {} | {bricks:>9.3} | {tree:>7.3} | {crossed:>8} / {whole:<11} | {:>9.1} MB | {:>9.1} MB",
                10.0 / f64::from(k),
                cells.map_or("       -".into(), |c| format!("{c:>8.1}")),
                crossed as f64 * BRICK_CELLS as f64 / 1048576.0,
                (cost.bricks * 512 + cost.opened * 64 * 16) as f64 / 1048576.0
            );
        }
    }
    // (the shapes alone: a brick read under n of them, each crossing it)
    println!("\none brick made from the shapes kept, each crossing it:");
    for n in [1usize, 4, 16, 64, 256] {
        let mut rng = tp_math::Mulberry32::new(3);
        let shapes: Vec<ModifyShape> = (0..n)
            .map(|_| {
                let p = DVec3::new(rng.next_f64(), rng.next_f64(), rng.next_f64()) * 0.16;
                let way = DVec3::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5, rng.next_f64() - 0.5).normalize();
                ModifyShape::Sphere { center: (p + way * 2.0).to_array(), radius_m: 2.0 }
            })
            .collect();
        let rasters: Vec<ShapeRaster<'_>> = shapes.iter().map(|s| ShapeRaster::new(s, DVec3::ZERO, DQuat::IDENTITY)).collect();
        let us = best(20, || {
            let t = Instant::now();
            let mut bits = [u16::MAX; 256];
            for s in &rasters {
                for (i, row) in bits.iter_mut().enumerate().filter(|r| *r.1 != 0) {
                    if let Some((a, b)) = s.row(0, 15, i as i32 & 15, i as i32 >> 4) {
                        *row &= !((u32::MAX >> (31 - (b - a)) << a) as u16);
                    }
                }
            }
            std::hint::black_box(bits);
            t.elapsed().as_secs_f64() * 1e6
        });
        println!("  {n:>4} shapes: {us:>8.1} us");
    }
    ExitCode::SUCCESS
}
