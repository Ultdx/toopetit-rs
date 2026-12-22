//! CPU-only measurements for repeated cuts through solid terrain. No window, streaming or I/O.
use super::*;
use crate::transactions::shape_contains;
use tp_voxel::BrickKey;

fn rock() -> (VoxelWorld, u8) {
    layered_rock(0)
}

fn layered_rock(extra: i32) -> (VoxelWorld, u8) {
    let mut w = VoxelWorld::new_empty(Palette::new());
    let m = w.palette.material_index("stone").unwrap();
    let other = w.palette.material_index("brick").unwrap();
    for x in -2..2 {
        for z in -2..4 {
            let col = w.terrain.ensure_column(x, z, 0);
            col.y_min_cm -= extra;
            let mut v = SparseVolume::new(IVec3::new(64, 224 + extra, 64));
            for a in 0..4 {
                for b in 0..14 + extra as u32 / 16 {
                    for c in 0..4 {
                        v.set_uniform(BrickKey::new(a, b, c), m);
                    }
                }
            }
            // An uncuttable inclusion inside some strokes.
            // A mixed but continuous base under every brick column.
            if extra != 0 {
                for a in 0..4 {
                    for c in 0..4 {
                        v.set(a * 16 + 5, 6, c * 16 + 3, other);
                    }
                }
            }
            for y in 0..224 + extra {
                v.set(37, y, 22, other);
            }
            v.dirty.clear();
            col.volume = Arc::new(v);
        }
    }
    w.refresh_statics();
    (w, m)
}

fn strokes(case: &str, step: i32) -> Vec<ModifyShape> {
    let f = |x: i32| f64::from(x) * 0.01;
    let slab = |x, end, z, depth, height| ModifyShape::Box {
        min: [f(x), 0., f(z)],
        max: [f(end), f(height), f(z + depth)],
    };
    match case {
        "slab" => vec![slab(-96, 96, 10 * step, 10, 160)],
        "bands" | "overlap" => (-80..80)
            .map(|x| {
                slab(
                    x,
                    x + 1,
                    x + step * if case == "bands" { 14 } else { 7 },
                    14,
                    144,
                )
            })
            .collect(),
        "sphere" => vec![ModifyShape::Sphere {
            center: [0., 0.72, f(5 * step)],
            radius_m: 0.08,
        }],
        "blade" => vec![ModifyShape::Blade {
            center: [0., 0.72, f(6 * step)],
            normal: [0., 0., 1.],
            half_width_m: 0.32,
            half_thickness_m: 0.05,
        }],
        _ => unreachable!(),
    }
}

fn count(w: &VoxelWorld, shapes: &[ModifyShape], m: u8) -> u64 {
    let mut n = 0;
    for shape in shapes {
        let (lo, hi) = crate::transactions::shape_world_aabb(shape);
        let a = ((lo - w.terrain.origin) * 100.).floor().as_ivec3();
        let b = ((hi - w.terrain.origin) * 100.).ceil().as_ivec3();
        for z in a.z..b.z {
            for y in a.y..b.y {
                for x in a.x..b.x {
                    let p = w.terrain.origin
                        + (IVec3::new(x, y, z).as_dvec3() + DVec3::splat(0.5)) * 0.01;
                    if shape_contains(shape, p) && w.terrain.terrain_cell(x, y, z) == Some(m) {
                        n += 1;
                    }
                }
            }
        }
    }
    n
}

#[test]
fn removal_batches_match_scalar_cells_and_order() {
    use crate::transactions::{TargetVolume, apply_shape_to_volume};
    let origin = DVec3::new(-0.2, 0.06, -0.75);
    for rotation in [glam::DQuat::IDENTITY, glam::DQuat::from_rotation_y(0.35)] {
        let mut v = SparseVolume::new(IVec3::new(31, 16, 16));
        for x in 0..2 {
            v.set_uniform(BrickKey::new(x, 0, 0), 2);
        }
        for y in 0..16 {
            v.set(14, y, 13, 3);
            v.set(3, y, 15, 0);
        }
        v.dirty.clear();
        let mut scalar = v.clone();
        let mut got = crate::taken::Taken { cells: vec![IVec3::NEG_Y], whole: Vec::new() };
        let mut want = got.cells.clone();
        let stone: Option<&[u8]> = Some(&[2]);
        let cases = [
            (
                ModifyShape::Sphere {
                    center: [-0.05, 0.12, -0.65],
                    radius_m: 0.07,
                },
                Some(&[][..]),
            ),
            (
                ModifyShape::Box {
                    min: [0.02, 0.195, -0.615],
                    max: [-0.175, 0.105, -0.815],
                },
                stone,
            ),
            (
                ModifyShape::Sphere {
                    center: [-0.05, 0.12, -0.65],
                    radius_m: 0.07,
                },
                stone,
            ),
            (
                ModifyShape::Blade {
                    center: [0.025, 0.121, -0.63],
                    normal: [0., 0., 1.],
                    half_width_m: 0.12,
                    half_thickness_m: 0.035,
                },
                stone,
            ),
            (
                ModifyShape::Box {
                    min: [-1.; 3],
                    max: [1.; 3],
                },
                None,
            ),
        ];
        for (shape, filter) in cases {
            let from = want.len();
            for bx in 0..2 {
                for y in 0..16 {
                    for z in 0..16 {
                        for x in bx * 16..bx * 16 + 16 {
                            let p = IVec3::new(x, y, z);
                            let centre =
                                origin + rotation * ((p.as_dvec3() + DVec3::splat(0.5)) * 0.01);
                            let m = scalar.get(x, y, z);
                            if m != 0
                                && filter.is_none_or(|f| f.contains(&m))
                                && shape_contains(&shape, centre)
                            {
                                scalar.set(x, y, z, 0);
                                want.push(p);
                            }
                        }
                    }
                }
            }
            let mut deltas = Vec::new();
            let changed = apply_shape_to_volume(
                TargetVolume::Column(0, 0),
                &mut v,
                origin,
                rotation,
                &shape,
                ModifyOp::Remove,
                0,
                filter,
                Some(&mut deltas),
                12,
                Some(&mut got),
            );
            assert_eq!(changed as usize, want.len() - from);
            assert_eq!(got.clone().into_cells(), want);
            assert_eq!(v.solid_count, scalar.solid_count);
            assert_eq!(v.revision, scalar.revision);
            assert_eq!(v.dirty, scalar.dirty);
            assert_eq!(v.counts, scalar.counts);
            for x in 0..2 {
                let k = BrickKey::new(x, 0, 0);
                assert_eq!(v.brick_data(k), scalar.brick_data(k));
                assert_eq!(
                    v.bricks.get(&k).map(|b| b.revision),
                    scalar.bricks.get(&k).map(|b| b.revision)
                );
            }
        }
    }
}

#[test]
#[ignore = "CPU repeated terrain removal timing"]
fn repeated_cuts() {
    for name in ["slab", "bands", "overlap", "sphere", "blade"] {
        let (mut w, m) = rock();
        w.granular_flow = true;
        w.terrain.snow_on_edits = true;
        w.blast_loose = 0.1;
        let mut totals = [0.; 9];
        let mut removed = 0;
        let mut dirty = 0;
        let mut faces = Vec::new();
        for step in 0..7 {
            let shapes = strokes(name, step);
            let ms = |start: Instant| start.elapsed().as_secs_f64() * 1000.;
            let t = Instant::now();
            let expected = count(&w, &shapes, m);
            totals[0] += ms(t);
            let t = Instant::now();
            let mut changed = 0;
            for &shape in &shapes {
                let cmd = Command::ModifyVolume {
                    shape,
                    op: ModifyOp::Remove,
                    material: 0,
                    only_materials: Some(vec![m]),
                    undo: UndoMode::None,
                    targets: None,
                };
                let CommandOutcome::Modify(report) = w.apply_command(cmd) else {
                    panic!("unexpected refusal")
                };
                changed += report.cells_changed;
            }
            totals[1] += ms(t);
            assert_eq!(expected, changed, "{name} at {step}");
            assert!(changed > 0);
            removed += changed;
            let t = Instant::now();
            w.refresh_statics();
            totals[2] += ms(t);
            assert_eq!(
                w.static_view_problem(),
                None,
                "{name} before simulation {step}"
            );
            let t = Instant::now();
            w.terrain_islands();
            totals[3] += ms(t);
            totals[6] += w.stats.islands_ms;
            let t = Instant::now();
            w.step_granular(true);
            totals[7] += ms(t);
            w.tick += 1;
            let t = Instant::now();
            w.step_granular(true);
            totals[8] += ms(t);
            w.tick += 1;
            let t = Instant::now();
            let edits = w.take_terrain_edits();
            dirty += edits.len();
            std::hint::black_box(w.ground_over(&edits, 0.16));
            totals[4] += ms(t);
            assert!(w.take_terrain_edits().is_empty());
            let t = Instant::now();
            let hit = w
                .raycast(DVec3::new(0.005, 0.725, 0.005), DVec3::Z, 2.)
                .expect("solid end");
            totals[5] += ms(t);
            faces.push((hit.point.z * 100.).round() as i32);
            assert_eq!(count(&w, &shapes, m), 0);
            w.refresh_statics();
            assert_eq!(
                w.static_view_problem(),
                None,
                "{name} after simulation {step}"
            );
        }
        assert!(faces.windows(2).all(|p| p[0] < p[1]), "{name}: {faces:?}");
        println!(
            "{name} cuts=7 cells={removed} dirty={dirty} face_cm={faces:?} mean_ms count/remove/statics/wake+islands/drain+ground/ray/islands/grains/next_grains {:.4?}",
            totals.map(|v| v / 7.)
        );
    }
}

#[test]
#[ignore = "CPU simulation after terrain removal, with threaded water"]
fn cut_steps() {
    use std::hash::{Hash, Hasher};
    use tp_physics::{GroundSourceAdapter, WaterLink, WaterStepInput};

    for (name, extra) in [
        ("slab", 0),
        ("bands", 0),
        ("bands", 256),
        ("overlap", 256),
        ("sphere", 256),
    ] {
        let (mut w, m) = layered_rock(extra);
        w.granular_flow = true;
        w.has_water = true;
        w.water.config.cell = 0.16;
        let mut link = WaterLink::new(
            w.water.origin,
            w.water.config,
            None,
            None,
            None,
            false,
            false,
            true,
        );
        let mut tile = Box::new([0.; 256]);
        tile[0] = 0.75;
        link.set_water(
            false,
            vec![(0, 0, tile)],
            Vec::new(),
            &mut GroundSourceAdapter(&mut w.water_ground()),
        );
        let mut hash = rustc_hash::FxHasher::default();
        let mut times = [0.; 6];
        let mut removed = 0;
        for step in 0..7 {
            let ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.;
            let shapes = strokes(name, step);
            let expected = count(&w, &shapes, m);
            let mut changed = 0;
            for shape in shapes {
                let cmd = Command::ModifyVolume {
                    shape,
                    op: ModifyOp::Remove,
                    material: 0,
                    only_materials: Some(vec![m]),
                    undo: UndoMode::None,
                    targets: None,
                };
                let CommandOutcome::Modify(report) = w.apply_command(cmd) else {
                    panic!("unexpected refusal")
                };
                changed += report.cells_changed;
            }
            assert_eq!(expected, changed);
            changed.hash(&mut hash);
            removed += changed;
            w.refresh_statics();
            let start = Instant::now();
            w.terrain_islands();
            times[0] += ms(start);
            times[1] += w.stats.islands_ms;
            for tick in 0..2 {
                let t = Instant::now();
                w.step_granular(true);
                times[2] += ms(t);
                let input = WaterStepInput {
                    tick: w.tick,
                    edits: std::mem::take(&mut w.water_input.edits),
                    ground: std::mem::take(&mut w.water_input.ground),
                    full_snapshot: true,
                    ..Default::default()
                };
                let mut g = w.water_ground();
                let mut air = w.water_air();
                let t = Instant::now();
                link.post(
                    input,
                    &mut GroundSourceAdapter(&mut g),
                    None::<&mut GroundSourceAdapter<'_, crate::water_world::WorldGround<'_>>>,
                    &mut air,
                    16,
                );
                times[3 + tick] += ms(t);
                let t = Instant::now();
                let snapshots = link.sync();
                times[5] += ms(t);
                assert_eq!(snapshots.len(), 1);
                for s in snapshots {
                    s.water_m3.to_bits().hash(&mut hash);
                    s.pocket_cells.hash(&mut hash);
                    s.asked_air_blocks.hash(&mut hash);
                    for tile in s.changed_tiles {
                        (tile.tx, tile.tz).hash(&mut hash);
                        tile.ground_m.map(f32::to_bits).hash(&mut hash);
                        tile.depth_m.map(f32::to_bits).hash(&mut hash);
                    }
                }
                w.tick += 1;
            }
            let hit = w
                .raycast(DVec3::new(0.005, 0.725, 0.005), DVec3::Z, 2.)
                .unwrap();
            hit.point.z.to_bits().hash(&mut hash);
            w.stats.islands.hash(&mut hash);
        }
        println!(
            "{name}+{extra} cells={removed} digest={:016x} mean_ms wake+islands/islands/grains/post/post_next/wait {:.4?}",
            hash.finish(),
            times.map(|v| v / 7.)
        );
    }
}
