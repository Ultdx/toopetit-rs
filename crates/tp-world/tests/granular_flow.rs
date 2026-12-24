//! The granular flow in the world (A6), at a world's budget a pass (`FLOW_CHECKS`): a pile of sand laid by hand slides down to its angle of repose (Invariant #8: the drop over the
//! 8-voxel base counted from the grain's own level); switched off, it keeps its shape; at a flatter angle of repose, its slope is flatter.

use glam::DVec3;
use tp_voxel::Palette;
use tp_world::{Command, FIXED_DT, VoxelWorld};

/// A flat world, a ball of sand of 30 cm laid on its ground, `seconds` stepped: the pile's heights over the ground every 10 cm out
/// from its middle, and the steps' longest (ms).
fn pile(flow: bool, set: impl FnOnce(&mut VoxelWorld, u8), seconds: usize) -> (Vec<f64>, f64) {
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    w.granular_flow = flow;
    let sand = w.palette.material_index("sand").unwrap();
    set(&mut w, sand);
    let (x, z) = (0.31, 0.27);
    let g = w.terrain.ground_height_m(x, z);
    w.apply_command(Command::Dig { center: DVec3::new(x, g + 0.25, z), radius_m: 0.3, material: Some(sand) });
    let mut worst = 0.0f64;
    for _ in 0..seconds * 60 {
        let t = std::time::Instant::now();
        w.step(FIXED_DT);
        worst = worst.max(t.elapsed().as_secs_f64() * 1e3);
    }
    let heights = (0..9).map(|k| w.terrain.ground_height_m(x + 0.1 * k as f64, z) - g).collect();
    (heights, worst)
}

/// The pile's slope between 10 cm and 50 cm out from its middle (degrees).
fn slope(h: &[f64]) -> f64 {
    ((h[1] - h[5]) / 0.4).atan().to_degrees()
}

#[test]
fn a_pile_of_sand_slides_to_its_angle_of_repose() {
    let (kept, _) = pile(false, |_, _| {}, 3);
    let (flowed, worst) = pile(true, |_, _| {}, 8);
    println!("off: {kept:.2?}; on: {flowed:.2?}, its slope {:.1}°, the longest step {worst:.1} ms", slope(&flowed));
    // (off: a ball, steep at its rim; on: a cone at sand's angle, 32° by the 8-voxel rule)
    assert!(kept[3] < 0.05 && kept[0] > 0.4, "switched off, the ball keeps its shape: {kept:.2?}");
    assert!(flowed[0] < kept[0] - 0.1, "its top comes down: {:.2} -> {:.2}", kept[0], flowed[0]);
    assert!(flowed[4] > 0.05, "it spreads past its rim: {flowed:.2?}");
    let s = slope(&flowed);
    assert!((25.0..=38.0).contains(&s), "at sand's angle of repose: {s:.1}°");
}

#[test]
fn a_flatter_angle_of_repose_leaves_a_flatter_pile_and_a_matter_switched_off_stays() {
    let (sand, _) = pile(true, |_, _| {}, 8);
    let (flat, _) = pile(true, |w, m| w.set_repose_deg(m, 15.0), 16);
    let (off, _) = pile(true, |w, m| w.set_granular_enabled(m, false), 3);
    println!("34°: {sand:.2?} ({:.1}°); 15°: {flat:.2?} ({:.1}°); off: {off:.2?}", slope(&sand), slope(&flat));
    assert!(slope(&flat) < slope(&sand) - 5.0, "flatter at 15°: {:.1}° against {:.1}°", slope(&flat), slope(&sand));
    assert!(off[0] > 0.4 && off[3] < 0.05, "switched off, it keeps its shape: {off:.2?}");
}

/// The flow lays no sand where a body is: a stone block resting beside the pile, the sand comes to rest against it, never in its box (it
/// slid into the place of trees lying in `dunes`).
#[test]
fn the_flow_lays_no_sand_in_a_bodys_place() {
    use glam::{DQuat, IVec3};
    use tp_voxel::SparseVolume;
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    w.granular_flow = true;
    let (x, z) = (0.31, 0.27);
    let g = w.terrain.ground_height_m(x, z);
    let stone = w.palette.material_index("stone").unwrap();
    let mut v = SparseVolume::new(IVec3::new(40, 20, 40));
    for k in 0..40 * 20 * 40 {
        v.set(k % 40, (k / 40) % 20, k / 800, stone);
    }
    // (its side 5 cm past the ball's rim: the sand comes to it by flowing)
    let block = w.add_object("block", tp_world::Mode::Rigid, v, DVec3::new(x + 0.35, g + 0.001, z - 0.2), DQuat::IDENTITY);
    for _ in 0..60 {
        w.step(FIXED_DT);
    }
    assert!(w.objects[block].body.is_some(), "a body");
    let sand = w.palette.material_index("sand").unwrap();
    w.apply_command(Command::Dig { center: DVec3::new(x, g + 0.25, z), radius_m: 0.3, material: Some(sand) });
    for _ in 0..480 {
        w.step(FIXED_DT);
    }
    // (the sand cells of the terrain where the block's matter is)
    let ob = &w.objects[block];
    let (lo, hi) = ob.world_aabb();
    let o = w.terrain.origin;
    let (a, b) = (((lo - o) * 100.0).floor().as_ivec3(), ((hi - o) * 100.0).ceil().as_ivec3());
    let mut inside = 0;
    for cz in a.z..=b.z {
        for cy in a.y..=b.y {
            for cx in a.x..=b.x {
                if w.terrain.terrain_cell(cx, cy, cz) != Some(sand) {
                    continue;
                }
                let p = o + (IVec3::new(cx, cy, cz).as_dvec3() + DVec3::splat(0.5)) * 0.01;
                let c = (ob.rotation.conjugate() * (p - ob.position) * 100.0).floor().as_ivec3();
                inside += usize::from(ob.volume.get(c.x, c.y, c.z) != 0);
            }
        }
    }
    let beside = w.terrain.ground_height_m(lo.x - 0.03, (lo.z + hi.z) * 0.5) - g;
    println!("the block {lo:.2} .. {hi:.2}; sand in its box {inside} cells, against it {beside:.2} m high");
    // (none laid there: a body pressed against the sand sinks a cell or two into it, the bug laid 4 357 cells in it)
    assert!(inside < 100, "sand laid in the block's place: {inside} cells");
    assert!(beside > 0.05, "the sand came to rest against it: {beside:.2} m");
}

/// Digging a tunnel beneath a tall sand pile (well past `ZONE_MARGIN = 24 cm`) must collapse all the way
/// through the sand roof to the surface without leaving a flat floating ceiling or tall 1×1 stalagmite spikes.
#[test]
fn a_tunnel_dug_in_sand_collapses_cleanly_without_floating_roof_or_spikes() {
    use glam::IVec3;
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    w.granular_flow = true;
    let sand = w.palette.material_index("sand").unwrap();
    let g = w.terrain.ground_height_m(0.32, 0.32);
    // Build a 1.6 m × 1.0 m × 1.6 m sand dune block directly on the terrain.
    let lo = DVec3::new(-0.48, g, -0.48);
    let hi = DVec3::new(1.12, g + 1.00, 1.12);
    w.apply_command(Command::ModifyVolume {
        shape: tp_world::ModifyShape::Box { min: lo.to_array(), max: hi.to_array() },
        op: tp_world::ModifyOp::Add,
        material: sand,
        targets: None,
        only_materials: None,
        undo: tp_world::UndoMode::None,
    });
    // Let outer rim settle briefly, then carve a horizontal tunnel 25 cm above the floor (leaving ~55 cm of sand roof above!).
    for _ in 0..30 {
        w.step(FIXED_DT);
    }
    for step in 0..5 {
        let z = -0.20 + step as f64 * 0.22;
        w.apply_command(Command::Dig {
            center: DVec3::new(0.32, g + 0.25, z),
            radius_m: 0.22,
            material: None,
        });
    }
    for _ in 0..360 {
        w.step(FIXED_DT);
    }
    // Check the tunnel core: zero overhanging sand roof cells (every solid sand cell must have solid matter beneath it).
    let o = w.terrain.origin;
    let base_y = ((g - o.y) * 100.0).round() as i32;
    let cx0 = ((0.18 - o.x) * 100.0).round() as i32;
    let cx1 = ((0.46 - o.x) * 100.0).round() as i32;
    let cz0 = ((-0.10 - o.z) * 100.0).round() as i32;
    let cz1 = ((0.60 - o.z) * 100.0).round() as i32;
    let mut overhangs = 0usize;
    let mut max_spike = 0i32;
    let col_top = |vx: i32, vz: i32| -> i32 {
        for vy in (base_y..base_y + 110).rev() {
            if w.terrain.terrain_cell(vx, vy, vz).unwrap_or(0) != 0 {
                return vy;
            }
        }
        base_y
    };
    for vz in cz0..=cz1 {
        for vx in cx0..=cx1 {
            for vy in (base_y + 2)..(base_y + 105) {
                if w.terrain.terrain_cell(vx, vy, vz) == Some(sand)
                    && w.terrain.terrain_cell(vx, vy - 1, vz) == Some(0)
                {
                    overhangs += 1;
                }
            }
            let h = col_top(vx, vz);
            let nb_min = [
                col_top(vx + 1, vz),
                col_top(vx - 1, vz),
                col_top(vx, vz + 1),
                col_top(vx, vz - 1),
            ]
            .into_iter()
            .min()
            .unwrap_or(h);
            max_spike = max_spike.max(h - nb_min);
        }
    }
    w.refresh_statics();
    println!("sand tunnel check: overhangs={overhangs}, max_spike={max_spike} cm, static_view={:?}", w.static_view_problem());
    assert_eq!(overhangs, 0, "sand tunnel roof must collapse completely without floating overhangs");
    assert!(max_spike <= 6, "fallen sand must spread smoothly without tall vertical spikes (max_spike={max_spike} cm)");
    assert!(w.static_view_problem().is_none(), "static view must stay synced (Invariant #12)");
    let _ = IVec3::ZERO;
}

/// Loose matter on an object, at the edge of a drop its own cells tell, where something else of the world stands: the grain that poured off was at once in that matter, was laid
/// back where it came from and poured off again, at every step, for good (seen after a blast, on what its thrown matter was laid on). It has nowhere to go: it stays.
#[test]
fn a_grain_with_no_room_beside_its_edge_stays_there() {
    use glam::{DQuat, IVec3};
    use tp_voxel::SparseVolume;
    let mut w = VoxelWorld::new_empty(Palette::new());
    w.terrain.active_radius_cols = 8;
    w.terrain.preload_around(DVec3::ZERO, 0, 400);
    w.granular_flow = true;
    let (sand, stone) = (w.palette.material_index("sand").unwrap(), w.palette.material_index("stone").unwrap());
    // (a post of 6 x 6 cells, 20 high, a slab of one cell of sand on it, in a block with air around it; and a frame that fills that air, another object's)
    let (side, post) = (16, 5..11);
    let block = |matter: &dyn Fn(bool, i32) -> u8| {
        let mut v = SparseVolume::new(IVec3::new(side, 24, side));
        for (x, y, z) in (0..side).flat_map(|x| (0..24).flat_map(move |y| (0..side).map(move |z| (x, y, z)))) {
            v.set(x, y, z, matter(post.contains(&x) && post.contains(&z), y));
        }
        v
    };
    let at = DVec3::new(0.3, w.terrain.ground_height_m(0.38, 0.38), 0.3);
    let holder = w.add_object("post", tp_world::Mode::Static, block(&|on, y| if on && y < 20 { stone } else { 0 }), at, DQuat::IDENTITY);
    w.add_object("frame", tp_world::Mode::Static, block(&|on, _| if on { 0 } else { stone }), at, DQuat::IDENTITY);
    w.step(FIXED_DT);
    let slab = tp_world::ModifyShape::Box { min: (at + DVec3::new(0.05, 0.2, 0.05)).to_array(), max: (at + DVec3::new(0.11, 0.21, 0.11)).to_array() };
    w.apply_command(Command::ModifyVolume { shape: slab, op: tp_world::ModifyOp::Add, material: sand, only_materials: None, undo: tp_world::UndoMode::None, targets: Some(vec![holder]) });
    let laid = |w: &VoxelWorld| {
        let mut n = 0;
        w.objects[holder].volume.each(|_, _, _, m| n += usize::from(m == sand));
        n
    };
    assert_eq!(laid(&w), 36, "a slab of one cell");
    let (mut flying, mut written) = (Vec::new(), 0);
    for k in 0..100 {
        let before = w.objects[holder].volume.clone();
        w.step(FIXED_DT);
        flying.push(w.granular.grains.len());
        written += usize::from(k >= 50 && !std::sync::Arc::ptr_eq(&w.objects[holder].volume, &before));
    }
    println!("grains in the air, step by step: {flying:?}; {written} of the last 50 steps wrote in it; {} spawned", w.granular.flown.spawned);
    assert_eq!((flying[50..].iter().sum::<usize>(), written, laid(&w)), (0, 0, 36));
}
